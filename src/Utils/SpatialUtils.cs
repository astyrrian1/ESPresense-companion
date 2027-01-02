using ESPresense.Extensions;
using ESPresense.Models;
using MathNet.Spatial.Euclidean;

namespace ESPresense.Utils;

/// <summary>
/// Utilities for spatial lookups and geometric operations
/// </summary>
public static class SpatialUtils
{
    /// <summary>
    /// Finds the floor that contains the given 3D location based on floor bounds
    /// </summary>
    public static Floor? FindFloorContaining(Point3D location, IEnumerable<Floor> floors)
    {
        foreach (var floor in floors)
        {
            if (floor.Bounds is not { Length: >= 2 })
                continue;

            var min = floor.Bounds[0];
            var max = floor.Bounds[1];

            if (location.X >= min.X && location.X <= max.X &&
                location.Y >= min.Y && location.Y <= max.Y &&
                location.Z >= min.Z && location.Z <= max.Z)
            {
                return floor;
            }
        }

        return null;
    }

    /// <summary>
    /// Finds all floors whose 3D bounding box contains the given location, ordered deterministically
    /// by lower Z bound ascending then floor ID.
    /// </summary>
    public static List<Floor> FindFloorsContaining(Point3D location, IEnumerable<Floor> floors)
    {
        var containing = new List<(Floor Floor, double MinZ)>();
        foreach (var floor in floors)
        {
            if (!TryGetBounds(floor, out var minX, out var maxX, out var minY, out var maxY, out var minZ, out var maxZ))
                continue;

            if (location.X >= minX && location.X <= maxX &&
                location.Y >= minY && location.Y <= maxY &&
                location.Z >= minZ && location.Z <= maxZ)
            {
                containing.Add((floor, minZ));
            }
        }

        return containing
            .OrderBy(f => f.MinZ)
            .ThenBy(f => f.Floor.Id, StringComparer.OrdinalIgnoreCase)
            .Select(f => f.Floor)
            .ToList();
    }

    /// <summary>
    /// Finds the floor(s) closest in 3D Euclidean distance to the given location based on their
    /// 3D bounding boxes, ordered deterministically by lower Z bound ascending then floor ID.
    /// </summary>
    public static List<Floor> FindNearestFloors(Point3D location, IEnumerable<Floor> floors)
    {
        const double tieEpsilon = 1e-9;
        var bestDist = double.MaxValue;
        var nearest = new List<(Floor Floor, double MinZ)>();

        foreach (var floor in floors)
        {
            if (!TryGetBounds(floor, out var minX, out var maxX, out var minY, out var maxY, out var minZ, out var maxZ))
                continue;

            var dx = location.X < minX ? minX - location.X : (location.X > maxX ? location.X - maxX : 0.0);
            var dy = location.Y < minY ? minY - location.Y : (location.Y > maxY ? location.Y - maxY : 0.0);
            var dz = location.Z < minZ ? minZ - location.Z : (location.Z > maxZ ? location.Z - maxZ : 0.0);
            var dist = Math.Sqrt(dx * dx + dy * dy + dz * dz);

            if (dist < bestDist - tieEpsilon)
            {
                bestDist = dist;
                nearest.Clear();
                nearest.Add((floor, minZ));
            }
            else if (Math.Abs(dist - bestDist) <= tieEpsilon)
            {
                nearest.Add((floor, minZ));
            }
        }

        return nearest
            .OrderBy(f => f.MinZ)
            .ThenBy(f => f.Floor.Id, StringComparer.OrdinalIgnoreCase)
            .Select(f => f.Floor)
            .ToList();
    }

    private static bool TryGetBounds(
        Floor floor,
        out double minX, out double maxX,
        out double minY, out double maxY,
        out double minZ, out double maxZ)
    {
        var bounds = floor.Bounds;
        if (bounds is not { Length: >= 2 })
        {
            minX = maxX = minY = maxY = minZ = maxZ = 0;
            return false;
        }

        var a = bounds[0];
        var b = bounds[1];
        if (!double.IsFinite(a.X) || !double.IsFinite(a.Y) || !double.IsFinite(a.Z) ||
            !double.IsFinite(b.X) || !double.IsFinite(b.Y) || !double.IsFinite(b.Z))
        {
            minX = maxX = minY = maxY = minZ = maxZ = 0;
            return false;
        }

        minX = Math.Min(a.X, b.X);
        maxX = Math.Max(a.X, b.X);
        minY = Math.Min(a.Y, b.Y);
        maxY = Math.Max(a.Y, b.Y);
        minZ = Math.Min(a.Z, b.Z);
        maxZ = Math.Max(a.Z, b.Z);
        return true;
    }

    /// <summary>
    /// Finds the floors whose z-range contains z, falling back to the floor nearest in z
    /// </summary>
    public static List<Floor> FindFloorsAt(double z, IEnumerable<Floor> floors)
    {
        var bounded = floors.Where(f => f.Bounds is { Length: >= 2 }).ToList();
        var containing = bounded.Where(f => f.Contained(z)).ToList();
        if (containing.Count > 0) return containing;

        var nearest = bounded.MinBy(f => Math.Max(0, Math.Max(f.Bounds![0].Z - z, z - f.Bounds[1].Z)));
        return nearest == null ? [] : [nearest];
    }

    /// <summary>
    /// Finds the room within a floor that contains the given location
    /// </summary>
    public static Room? FindRoomContaining(Point3D location, Floor? floor)
    {
        if (floor == null)
            return null;

        return floor.Rooms.Values.FirstOrDefault(room =>
            room.Polygon?.EnclosesPoint(location.ToPoint2D()) ?? false);
    }

    /// <summary>
    /// Finds the room for a located device: the room containing the point, otherwise the nearest
    /// room whose boundary is within <paramref name="maxDistance"/> metres.
    ///
    /// A multilateration fix is metres uncertain, but room polygons leave gaps at walls and
    /// doorways and stop at the outside wall, so a fix for someone indoors often lands in no room
    /// at all. The location stays as solved; only the room label falls back, so neither the Kalman
    /// filter nor motion weighting is biased towards room boundaries.
    /// </summary>
    public static Room? FindRoomNearest(Point3D location, IEnumerable<Room> rooms, double maxDistance)
    {
        var point = location.ToPoint2D();
        Room? nearest = null;
        var nearestDistance = maxDistance;

        foreach (var room in rooms)
        {
            var polygon = room.Polygon;
            if (polygon == null) continue;
            if (polygon.EnclosesPoint(point)) return room;
            if (maxDistance <= 0) continue;

            var distance = DistanceToEdge(polygon, point);
            var better = nearest == null ? distance <= maxDistance : distance < nearestDistance;
            if (!better) continue; // written so a NaN fix never gets a room and ties preserve floor order
            nearestDistance = distance;
            nearest = room;
        }

        return nearest;
    }

    /// <summary>
    /// Distance from a point to the nearest wall of a polygon. Works from the vertices because
    /// Polygon2D.Edges throws on a repeated vertex, which a hand-drawn room can easily have.
    /// </summary>
    public static double DistanceToEdge(Polygon2D polygon, Point2D point)
    {
        var vertices = polygon.Vertices.ToArray();
        var nearest = double.PositiveInfinity;

        for (var i = 0; i < vertices.Length; i++)
        {
            var start = vertices[i];
            var along = vertices[(i + 1) % vertices.Length] - start;
            var lengthSquared = along.DotProduct(along);
            var t = lengthSquared > 0 ? Math.Clamp((point - start).DotProduct(along) / lengthSquared, 0, 1) : 0;
            nearest = Math.Min(nearest, (start + t * along).DistanceTo(point));
        }

        return nearest;
    }

    /// <summary>
    /// Finds both floor and room containing the given location
    /// </summary>
    public static (Floor? floor, Room? room) FindFloorAndRoom(Point3D location, IEnumerable<Floor> floors)
    {
        var floor = FindFloorContaining(location, floors);
        var room = FindRoomContaining(location, floor);
        return (floor, room);
    }
}
