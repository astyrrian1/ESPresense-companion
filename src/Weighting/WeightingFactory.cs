namespace ESPresense.Weighting;

using ESPresense.Models;

/// <summary>
/// Factory for creating IWeighting instances from configuration
/// </summary>
public static class WeightingFactory
{
    /// <summary>
    /// Creates an IWeighting instance from ConfigWeighting, defaulting to Gaussian if not specified
    /// </summary>
    public static IWeighting Create(ConfigWeighting? config)
    {
        // If no config provided, return default Gaussian weighting
        if (config == null)
            return new GaussianWeighting(null);

        return config.Algorithm?.ToLowerInvariant() switch
        {
            "equal" => new EqualWeighting(),
            "linear" => new LinearWeighting(config.Props),
            "gaussian" => new GaussianWeighting(config.Props),
            "distance_gaussian" => new DistanceGaussianWeighting(config.Props),
            "exponential" => new ExponentialWeighting(config.Props),
            _ => new GaussianWeighting(config.Props)
        };
    }

    /// <summary>
    /// Computes normalized-ready weights for <paramref name="nodes"/> using <paramref name="weighting"/>.
    /// Non-finite distances receive zero weight; if all weights underflow to zero (e.g. small distance
    /// sigma with only distant readings), falls back to uniform weights over finite-distance readings
    /// so solvers never see a zero-loss objective.
    /// </summary>
    public static (double[] Weights, double WeightSum) ComputeWeights(IWeighting weighting, DeviceToNode[] nodes)
    {
        var weights = new double[nodes.Length];
        var sum = 0.0;
        for (var i = 0; i < nodes.Length; i++)
        {
            var dist = nodes[i].Distance;
            if (!double.IsFinite(dist))
                continue;

            var w = weighting.Get(i, nodes.Length, dist);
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
                    weights[i] = 1.0;
                    sum += 1.0;
                }
                else
                {
                    weights[i] = 0.0;
                }
            }

            if (!(sum > 0))
                sum = 1.0;
        }

        return (weights, sum);
    }
}
