namespace ESPresense.Weighting;

public interface IWeighting
{
    double Get(int index, int total);

    /// <summary>
    /// Computes the weight for a node reading at rank <paramref name="index"/> of <paramref name="total"/>
    /// with measured physical <paramref name="distance"/> in meters.
    /// Defaults to rank-based <see cref="Get(int, int)"/> for weightings that ignore distance.
    /// </summary>
    double Get(int index, int total, double distance) => Get(index, total);
}