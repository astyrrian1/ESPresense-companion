namespace ESPresense.Weighting;

/// <summary>
/// Physical-distance Gaussian weighting: w(d) = exp(-0.5 * (max(0, d) / sigma)^2).
/// Unlike rank-based GaussianWeighting, each node's weight depends only on its measured distance
/// in meters so expiring distant nodes does not reshuffle the relative weights of closer nodes.
/// </summary>
public class DistanceGaussianWeighting : IWeighting
{
    private const double DefaultSigma = 3.0;
    private readonly double _sigma;

    public DistanceGaussianWeighting(Dictionary<string, double>? props)
    {
        var sigma = props != null && props.TryGetValue("sigma", out var configured) ? configured : DefaultSigma;
        _sigma = double.IsFinite(sigma) && sigma > 0 ? sigma : DefaultSigma;
    }

    public double Get(int index, int total)
    {
        if (total <= 1)
            return 1.0;

        var x = (double)index / (total - 1);
        return Math.Exp(-0.5 * x * x);
    }

    public double Get(int index, int total, double distance)
    {
        if (!double.IsFinite(distance))
            return 0.0;

        var d = Math.Max(0.0, distance);
        var ratio = d / _sigma;
        return Math.Exp(-0.5 * ratio * ratio);
    }
}
