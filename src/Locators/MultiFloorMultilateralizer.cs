using ESPresense.Utils;
using ESPresense.Extensions;
using ESPresense.Models;
using ESPresense.Weighting;
using MathNet.Numerics.LinearAlgebra;
using MathNet.Numerics.Optimization;
using MathNet.Spatial.Euclidean;

namespace ESPresense.Locators;

public class MultiFloorMultilateralizer : ILocate
{
    internal const int MinimumReadings = 4;

    private readonly Device _device;
    private readonly State _state;
    private readonly IWeighting _weighting;

    /// <summary>Replaces the configured weighting; tests use it to act between taking the readings and solving.</summary>
    internal IWeighting Weighting { init => _weighting = value; }
    private readonly ILogger _logger;

    /// <param name="logger">Null discards; <see cref="ESPresense.Models.ScenarioFactory"/> passes one from the host.</param>
    public MultiFloorMultilateralizer(Device device, State state, ILogger<MultiFloorMultilateralizer>? logger = null)
    {
        _device = device;
        _logger = logger ?? Microsoft.Extensions.Logging.Abstractions.NullLogger<MultiFloorMultilateralizer>.Instance;
        _state = state;

        // Load weighting from MultiFloor config, defaulting to Gaussian if not specified
        _weighting = WeightingFactory.Create(state.Config?.Locators?.MultiFloor?.Weighting);
    }

    public bool Locate(Scenario scenario)
    {
        var confidence = scenario.Confidence;
        double[]? solvedWeights = null;
        var solver = new NelderMeadSimplex(1e-7, 10000);

        double Error(IList<double> x, DeviceToNode dn) => (new Point3D(x[0], x[1], x[2]).DistanceTo(dn.Node!.Location)*x[3]) - dn.Distance;
        var nodes = scenario.TakeReadings(_device).OrderBy(a => a.Distance).ToArray();
        var (weights, weightSum) = ComputePrecisionWeights(_weighting, nodes);

        var floorBoxes = SnapshotFloorBoxes(_state.Floors.Values);

        var obj = ObjectiveFunction.Value(x =>
        {
            scenario.ThrowIfSuperseded();
            var boundsPenalty = 0.0;
            if (floorBoxes.Count > 0)
            {
                var boxDist = DistanceToFloorVolumes(x[0], x[1], x[2], floorBoxes);
                var scaleDist = x[3] < 0.5 ? 0.5 - x[3] : (x[3] > 1.5 ? x[3] - 1.5 : 0.0);
                var outDist = Math.Sqrt(boxDist * boxDist + scaleDist * scaleDist);
                if (outDist > 0)
                    boundsPenalty = Math.Pow(5, 1 + Math.Min(outDist, 200));
            }

            var weightedSum = 0.0;
            for (var i = 0; i < nodes.Length; i++)
            {
                var w = weights[i];
                if (w <= 0) continue;
                var err = Error(x, nodes[i]);
                weightedSum += w * err * err;
            }

            return boundsPenalty + Math.Pow(5*(1 - x[3]), 2) + weightedSum / weightSum;
        });
        var pos = nodes.Select(a => a.Node!.Location).ToList();

        // Preserve presence and last-known placement without producing a new position.
        if (pos.Count < MinimumReadings)
        {
            scenario.Minimum = nodes.Min(a => (double?)a.Distance);
            scenario.LastHit = nodes.Max(a => a.LastHit);
            scenario.Fixes = pos.Count;
            scenario.Scale = 1;
            confidence = 0;
        }
        else
        {
            var rawNearestSeed = SameFloor(pos[0], pos[1], floorBoxes)
                ? Point3D.MidPoint(pos[0], pos[1])
                : pos[0];
            var nearestSeed = ClampToFloorVolumes(rawNearestSeed, floorBoxes);
            var usePreviousSeed = scenario.HasPosition && (confidence ?? 0) >= 5 && IsFinite(scenario.Location);
            var guess = usePreviousSeed
                ? ClampToFloorVolumes(scenario.Location, floorBoxes)
                : nearestSeed;

            try
            {
                var rawScale = scenario.Scale is { } s && double.IsFinite(s) ? s : 1.0;
                var initScale = floorBoxes.Count > 0 ? Math.Clamp(rawScale, 0.5, 1.5) : rawScale;
                var init = Vector<double>.Build.Dense(new double[]
                {
                    guess.X,
                    guess.Y,
                    guess.Z,
                    initScale
                });
                MinimizationResult? result = null;
                Exception? primaryEx = null;
                try
                {
                    result = solver.FindMinimum(obj.Fork(), init);
                }
                catch (Exception ex) when (ex is not ReadingsSupersededException)
                {
                    primaryEx = ex;
                }

                // Escape vertical mirror basins or recover from a failed primary solve when seeded
                // from a previous fix that is far from the closest readings or on a different floor.
                var tryAltStart = usePreviousSeed && (
                    result == null ||
                    !IsValidResult(result) ||
                    guess.DistanceTo(nearestSeed) > 1.5 ||
                    !SameFloor(guess, pos[0], floorBoxes));

                if (tryAltStart)
                {
                    var altInit = Vector<double>.Build.Dense(new double[]
                    {
                        nearestSeed.X,
                        nearestSeed.Y,
                        nearestSeed.Z,
                        1.0
                    });
                    try
                    {
                        var altResult = solver.FindMinimum(obj.Fork(), altInit);
                        if (IsValidResult(altResult) &&
                            (result == null || !IsValidResult(result) ||
                             altResult.FunctionInfoAtMinimum.Value < result.FunctionInfoAtMinimum.Value))
                        {
                            result = altResult;
                        }
                    }
                    catch (Exception ex) when (ex is not ReadingsSupersededException)
                    {
                        primaryEx ??= ex;
                    }
                }

                if (result == null || !IsValidResult(result))
                    throw primaryEx ?? new InvalidOperationException("MultiFloor solver returned non-finite location.");

                // A close node constrains a sphere, with positions both above and below it. The
                // first simplex can settle on the wrong side even with exact ranges; let the other
                // nodes compare that fit with its vertical reflection before choosing the position.
                var reflectedZ = 2 * pos[0].Z - result.MinimizingPoint[2];
                if (nodes.Length >= 4 && result.FunctionInfoAtMinimum.Value > 1e-7 &&
                    Math.Abs(reflectedZ - result.MinimizingPoint[2]) > 0.1)
                {
                    var reflectedPos = ClampToFloorVolumes(
                        new Point3D(result.MinimizingPoint[0], result.MinimizingPoint[1], reflectedZ),
                        floorBoxes);
                    var reflected = Vector<double>.Build.Dense(new double[]
                    {
                        reflectedPos.X,
                        reflectedPos.Y,
                        reflectedPos.Z,
                        floorBoxes.Count > 0 ? Math.Clamp(result.MinimizingPoint[3], 0.5, 1.5) : result.MinimizingPoint[3]
                    });
                    try
                    {
                        // MathNet objectives hold mutable evaluation state; a retry must not change
                        // the first result's recorded point or score while we compare the two.
                        var alternative = solver.FindMinimum(obj.Fork(), reflected);
                        if (IsValidResult(alternative) &&
                            alternative.FunctionInfoAtMinimum.Value < result.FunctionInfoAtMinimum.Value)
                        {
                            result = alternative;
                        }
                    }
                    catch (Exception ex) when (ex is not ReadingsSupersededException)
                    {
                        // Keep the completed first fit if the alternative does not converge.
                    }
                }

                var solvedPos = new Point3D(result.MinimizingPoint[0], result.MinimizingPoint[1], result.MinimizingPoint[2]);
                var solvedScale = result.MinimizingPoint[3];
                if (floorBoxes.Count > 0)
                {
                    solvedPos = ClampToFloorVolumes(solvedPos, floorBoxes);
                    solvedScale = Math.Clamp(solvedScale, 0.5, 1.5);
                }

                scenario.UpdateLocation(solvedPos);
                scenario.Scale = solvedScale;
                solvedWeights = weights;
                scenario.Fixes = pos.Count;
                scenario.Minimum = nodes.Min(a => (double?) a.Distance);
                scenario.LastHit = nodes.Max(a => a.LastHit);
                scenario.Error = result.FunctionInfoAtMinimum.Value;

                if (nodes.Length >= 2)
                {
                    var measuredDistances = nodes.Select(dn => dn.Distance).ToList();
                    var calculatedDistances = nodes.Select(dn => scenario.Location.DistanceTo(dn.Node!.Location)).ToList();
                    scenario.PearsonCorrelation = MathUtils.CalculatePearsonCorrelation(measuredDistances, calculatedDistances);
                }
                else
                {
                    scenario.PearsonCorrelation = null; // Not enough data points
                }

                // Calculate number of possible nodes (all nodes since MultiFloor is floor-agnostic)
                // Note: This includes offline nodes since we don't have NodeTelemetryStore access
                int nodesPossibleTotal = _state.Nodes.Values.Count();

                // Use the centralized confidence calculation
                confidence = MathUtils.CalculateConfidence(
                    scenario.Error,
                    scenario.PearsonCorrelation,
                    nodes.Length,
                    nodesPossibleTotal
                );
            }
            catch (Exception ex) when (ex is not ReadingsSupersededException)
            {
                confidence = 1;
                scenario.Scale = 1;
                scenario.UpdateLocation(IsFinite(guess) ? guess : nearestSeed);
                _logger.LogError("Error finding location for {Device}: {Message}", _device, ex.Message);
            }
        }

        scenario.Confidence = confidence;
        scenario.Trace = pos.Count < MinimumReadings
            ? LocatorTrace.NoFix(null, nodes)
            : LocatorTrace.Finished(null, nodes, solvedWeights, scenario.Fit, scenario.Scale ?? 1);

        if (confidence <= 0) return false;
        if (Math.Abs(scenario.Location.DistanceTo(scenario.LastLocation)) < 0.1) return false;

        // Prefer floors whose 3D bounding box contains the location, then floors nearest in 3D
        // (so small vertical Kalman overshoots above a single-story wing stay on that wing's floor),
        // falling back to z-only lookup only when no bounded floors exist.
        var allFloors = _state.Floors.Values;
        var floors = SpatialUtils.FindFloorsContaining(scenario.Location, allFloors);
        if (floors.Count == 0)
            floors = SpatialUtils.FindNearestFloors(scenario.Location, allFloors);
        if (floors.Count == 0)
            floors = SpatialUtils.FindFloorsAt(scenario.Location.Z, allFloors);
        var snapDistance = floors.FirstOrDefault()?.RoomSnapDistance ?? 0;
        var room = SpatialUtils.FindRoomNearest(scenario.Location, floors.SelectMany(a => a.Rooms.Values), snapDistance);
        if (scenario.Room != room) scenario.Room = room;
        scenario.Floor = room?.Floor ?? floors.FirstOrDefault();
        _logger.LogDebug("New location {Device} {Room}@{Location}", _device, scenario.Room?.Name ?? "Unknown", scenario.Location);
        return true;
    }

    private static (double[] Weights, double WeightSum) ComputePrecisionWeights(IWeighting weighting, DeviceToNode[] nodes)
    {
        var weights = new double[nodes.Length];
        var sum = 0.0;
        for (var i = 0; i < nodes.Length; i++)
        {
            var dn = nodes[i];
            if (!double.IsFinite(dn.Distance))
                continue;

            var w = weighting.Get(i, nodes.Length, dn.Distance) * RangePrecision(dn);
            if (double.IsFinite(w) && w > 0)
            {
                weights[i] = w;
                sum += w;
            }
        }

        if (!(sum > 0) || !double.IsFinite(sum))
        {
            sum = 0.0;
            for (var i = 0; i < nodes.Length; i++)
            {
                if (double.IsFinite(nodes[i].Distance))
                {
                    var w = RangePrecision(nodes[i]);
                    weights[i] = w;
                    sum += w;
                }
                else
                {
                    weights[i] = 0.0;
                }
            }

            if (!(sum > 0) || !double.IsFinite(sum))
                sum = 1.0;
        }

        return (weights, sum);
    }

    private static double RangePrecision(DeviceToNode reading)
    {
        // RSSI-derived range error grows with range. Rank alone gives a one-metre reading nearly
        // the same influence as a much longer one, letting several distant nodes overwhelm it.
        // Use relative-range precision, with reported variance reducing unstable readings further.
        var variance = reading.DistVar is { } v && double.IsFinite(v) && v > 0 ? v : 0;

        // A one-square-metre floor caps precision for sub-metre, zero-variance or missing-variance
        // readings: a steady signal can still have calibration error, so it must not pin the fit.
        return 1 / Math.Max(1, reading.Distance * reading.Distance + variance);
    }

    private readonly record struct FloorBox(
        Floor Floor,
        double MinX, double MaxX,
        double MinY, double MaxY,
        double MinZ, double MaxZ)
    {
        public bool Contains(Point3D p) =>
            p.X >= MinX && p.X <= MaxX &&
            p.Y >= MinY && p.Y <= MaxY &&
            p.Z >= MinZ && p.Z <= MaxZ;

        public double DistanceTo(double x, double y, double z)
        {
            var dx = x < MinX ? MinX - x : (x > MaxX ? x - MaxX : 0.0);
            var dy = y < MinY ? MinY - y : (y > MaxY ? y - MaxY : 0.0);
            var dz = z < MinZ ? MinZ - z : (z > MaxZ ? z - MaxZ : 0.0);
            return Math.Sqrt(dx * dx + dy * dy + dz * dz);
        }
    }

    private static List<FloorBox> SnapshotFloorBoxes(IEnumerable<Floor> floors)
    {
        var boxes = new List<FloorBox>();
        foreach (var floor in floors)
        {
            var bounds = floor.Bounds;
            if (bounds is not { Length: >= 2 }) continue;
            var a = bounds[0];
            var b = bounds[1];
            if (!IsFinite(a) || !IsFinite(b)) continue;
            boxes.Add(new FloorBox(
                floor,
                Math.Min(a.X, b.X), Math.Max(a.X, b.X),
                Math.Min(a.Y, b.Y), Math.Max(a.Y, b.Y),
                Math.Min(a.Z, b.Z), Math.Max(a.Z, b.Z)));
        }
        return boxes;
    }

    private static bool IsFinite(Point3D p) =>
        double.IsFinite(p.X) && double.IsFinite(p.Y) && double.IsFinite(p.Z);

    private static bool IsValidResult(MinimizationResult result) =>
        double.IsFinite(result.FunctionInfoAtMinimum.Value) &&
        result.MinimizingPoint.Count >= 4 &&
        double.IsFinite(result.MinimizingPoint[0]) &&
        double.IsFinite(result.MinimizingPoint[1]) &&
        double.IsFinite(result.MinimizingPoint[2]) &&
        double.IsFinite(result.MinimizingPoint[3]);

    private static double DistanceToFloorVolumes(double x, double y, double z, List<FloorBox> floorBoxes)
    {
        var best = double.MaxValue;
        foreach (var box in floorBoxes)
        {
            var d = box.DistanceTo(x, y, z);
            if (d < best) best = d;
            if (best == 0.0) return 0.0;
        }
        return best;
    }

    private static Point3D ClampToFloorVolumes(Point3D p, List<FloorBox> floorBoxes)
    {
        if (floorBoxes.Count == 0 || !IsFinite(p)) return p;

        var bestPoint = p;
        var bestDistSq = double.MaxValue;
        foreach (var box in floorBoxes)
        {
            var cx = Math.Clamp(p.X, box.MinX, box.MaxX);
            var cy = Math.Clamp(p.Y, box.MinY, box.MaxY);
            var cz = Math.Clamp(p.Z, box.MinZ, box.MaxZ);
            var dx = p.X - cx;
            var dy = p.Y - cy;
            var dz = p.Z - cz;
            var distSq = dx * dx + dy * dy + dz * dz;
            if (distSq < bestDistSq)
            {
                bestDistSq = distSq;
                bestPoint = new Point3D(cx, cy, cz);
                if (distSq == 0.0) return p;
            }
        }
        return bestPoint;
    }

    private static bool SameFloor(Point3D a, Point3D b, List<FloorBox> floorBoxes)
    {
        if (floorBoxes.Count == 0) return true;
        var floorsA = MatchingFloors(a, floorBoxes);
        var floorsB = MatchingFloors(b, floorBoxes);
        return floorsA.Any(fa => floorsB.Contains(fa));
    }

    private static List<Floor> MatchingFloors(Point3D p, List<FloorBox> floorBoxes)
    {
        var containing = floorBoxes.Where(b => b.Contains(p)).Select(b => b.Floor).ToList();
        if (containing.Count > 0) return containing;

        const double tieEpsilon = 1e-9;
        var bestDist = double.MaxValue;
        var nearest = new List<Floor>();
        foreach (var box in floorBoxes)
        {
            var d = box.DistanceTo(p.X, p.Y, p.Z);
            if (d < bestDist - tieEpsilon)
            {
                bestDist = d;
                nearest.Clear();
                nearest.Add(box.Floor);
            }
            else if (Math.Abs(d - bestDist) <= tieEpsilon)
            {
                nearest.Add(box.Floor);
            }
        }
        return nearest;
    }
}
