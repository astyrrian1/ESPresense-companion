using ESPresense.Models;

namespace ESPresense.Services;

/// <summary>What one fusion pass chose for a device.</summary>
/// <param name="Best">The scenario to report, or null when no scenario is current.</param>
/// <param name="Moved">How many eligible scenarios' locators reported a new position this pass.</param>
/// <param name="Solved">Whether the position fed to the device filter came from a fit. The winning room scenario can differ.</param>
public sealed record FusionResult(Scenario? Best, int Moved, bool Solved, bool HoldChanged = false);

/// <summary>Fuses eligible scenarios into one answer and applies <see cref="LocationHold"/>. Behavior and rationale: specs/fusion.md.</summary>
public static class ScenarioFusion
{
    public static FusionResult Update(Device device, ConfigFiltering filtering, DateTime now)
    {
        device.LastCalculated = now;
        var located = device.Scenarios.AsParallel()
            .Select(s =>
            {
                var before = s.FitVersion;
                var movedNow = s.Locate();
                return (Scenario: s, Moved: movedNow, Fitted: s.FitVersion != before);
            })
            .ToArray();

        var current = device.Scenarios.Where(s => s.Current && s.HasPosition).ToList();
        var candidates = current.Where(s => !s.IsNearestNode && s.Confidence > 0).ToList();
        // Eligibility precedes probability smoothing.
        if (candidates.Count == 0)
            candidates = current.Where(s => s.IsNearestNode && s.Confidence > 0).ToList();
        if (candidates.Count == 0)
            candidates = current.Where(s => !s.IsNearestNode).ToList();
        var eligible = candidates.ToHashSet();
        var fitted = located.Where(s => s.Fitted).Select(s => s.Scenario).ToHashSet();
        var moved = located.Count(s => s.Moved && eligible.Contains(s.Scenario));

        // Only a fix found on this pass: a scenario stays Current while one node still hears the device, and
        // feeding its old fit again would count it twice and keep the filter from starting over after a gap.
        var kalmanSource = candidates
            .Where(s => fitted.Contains(s))
            .OrderByDescending(s => s.Confidence)
            .FirstOrDefault();

        // The raw fit: the scenario's Location is already Kalman-smoothed, and smoothing it twice doubles the lag
        if (kalmanSource != null)
            device.UpdateLocation(kalmanSource.Fit);

        // Predicted location from the updated Kalman filter (x̂ₖ|ₖ⁻¹)
        var (predictedLocation, _) = device.KalmanFilter.GetPrediction();

        foreach (var scenario in device.Scenarios)
        {
            if (!eligible.Contains(scenario))
            {
                scenario.WeightedConfidence = 0;
                scenario.Probability = 0;
                continue;
            }

            double delta = predictedLocation.DistanceTo(scenario.Location);
            double mcw = Math.Exp(-(delta * delta) / (2 * filtering.MotionSigma * filtering.MotionSigma));
            scenario.WeightedConfidence = (scenario.Confidence ?? 0) * mcw;
        }

        double totalWeightedConfidence = device.Scenarios.Sum(s => s.WeightedConfidence);
        if (totalWeightedConfidence > 0)
        {
            var priorWeight = filtering.SmoothingWeight;
            var newDataWeight = 1.0 - priorWeight;

            foreach (var scenario in device.Scenarios)
            {
                double newProb = scenario.WeightedConfidence / totalWeightedConfidence;
                scenario.Probability = priorWeight * scenario.Probability + newDataWeight * newProb;
            }

            double sumProb = device.Scenarios.Sum(s => s.Probability);
            if (sumProb > 0)
            {
                foreach (var scenario in device.Scenarios)
                    scenario.Probability /= sumProb;
            }
            else
            {
                // A newly eligible tier can have no prior, even with SmoothingWeight == 1.
                foreach (var scenario in candidates)
                    scenario.Probability = scenario.WeightedConfidence / totalWeightedConfidence;
            }
        }

        var best = candidates
            .OrderByDescending(s => s.Probability)
            .ThenByDescending(s => s.Confidence)
            .ThenBy(s => device.Scenarios.IndexOf(s))
            .FirstOrDefault();

        device.BestScenario = best;
        // Hold the reported floor and room until a challenger earns the switch; away starts over
        var holdChanged = best != null && !device.IsAnchored
            ? device.Hold.Update(best.Floor, best.Room, best.Location, now, filtering)
            : device.Hold.Reset();

        return new FusionResult(best, moved, kalmanSource is { Confidence: > 0, Trace.Outcome: LocatorOutcome.Solved }, holdChanged);
    }
}
