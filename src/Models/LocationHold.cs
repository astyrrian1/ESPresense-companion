using ESPresense.Extensions;
using ESPresense.Utils;
using MathNet.Spatial.Euclidean;

namespace ESPresense.Models;

/// <summary>
/// Holds the reported floor and room for a device until a challenger holds the lead long enough
/// to earn the switch (#1827):
/// - Room (same floor): a fix still within <see cref="ConfigFiltering.RoomMargin"/> metres of the
///   current room's wall keeps the current room. Beyond that, a different room (or none) must hold
///   for <see cref="ConfigFiltering.RoomHold"/> seconds.
/// - Floor: a different floor must hold for <see cref="ConfigFiltering.FloorHold"/> seconds. Its room
///   is taken as it is at that moment. While a floor challenge is pending, the room stays put too.
/// A setting of 0 turns that part off.
/// </summary>
public sealed class LocationHold
{
    /// <summary>Immutable atomic view of the held place and any active challenger.</summary>
    public sealed record Snapshot(
        bool IsHeld,
        Floor? Floor,
        Room? Room,
        string? Challenger,
        DateTime? ChallengerSince);

    private static readonly Snapshot EmptySnapshot = new(false, null, null, null, null);

    private readonly object _lock = new();
    private volatile Snapshot _current = EmptySnapshot;

    private bool _held;
    private Floor? _floor;
    private Room? _room;
    private Floor? _challengerFloor;
    private DateTime _floorSince;
    private bool _floorChallenge;
    private Room? _challengerRoom;
    private DateTime _roomSince;
    private bool _roomChallenge;

    /// <summary>Atomic snapshot of the held floor, room, and pending challenger for concurrent readers.</summary>
    public Snapshot Current => _current;

    /// <summary>Whether a floor and room have been taken since the last <see cref="Reset"/></summary>
    public bool IsHeld => _current.IsHeld;

    public Floor? Floor => _current.Floor;
    public Room? Room => _current.Room;

    /// <summary>What's waiting to take over, if anything: a floor, or a room on the current floor</summary>
    public string? Challenger => _current.Challenger;

    /// <summary>When <see cref="Challenger"/> started leading</summary>
    public DateTime? ChallengerSince => _current.ChallengerSince;

    /// <summary>Forget everything: the next <see cref="Update"/> is taken as it is. Returns true if a place was held.</summary>
    public bool Reset()
    {
        lock (_lock)
        {
            var wasHeld = _held;
            _held = false;
            _floor = null;
            _room = null;
            _floorChallenge = false;
            _roomChallenge = false;
            _challengerFloor = null;
            _challengerRoom = null;
            _current = EmptySnapshot;
            return wasHeld;
        }
    }

    /// <param name="floor">The best scenario's floor this pass</param>
    /// <param name="room">The best scenario's room this pass</param>
    /// <param name="at">The position the room was worked out from</param>
    /// <returns>Whether the held floor or room changed</returns>
    public bool Update(Floor? floor, Room? room, Point3D at, DateTime now, ConfigFiltering settings)
    {
        lock (_lock)
        {
            if (!_held || (_floor == null && _room == null))
            {
                var changed = !_held || _floor != floor || _room != room;
                Take(floor, room);
                return changed;
            }

            if (floor != _floor)
            {
                _roomChallenge = false;
                _challengerRoom = null;
                if (!_floorChallenge || _challengerFloor != floor)
                {
                    _floorChallenge = true;
                    _challengerFloor = floor;
                    _floorSince = now;
                }
                else if (now < _floorSince)
                {
                    // Guard against backward wall-clock/NTP jumps stretching the hold duration.
                    _floorSince = now;
                }

                if ((now - _floorSince).TotalSeconds < settings.FloorHold)
                {
                    PublishSnapshot();
                    return false;
                }

                Take(floor, room);
                return true;
            }

            _floorChallenge = false;
            _challengerFloor = null;

            if (room == _room || (_room?.Polygon is { } polygon && settings.RoomMargin > 0 &&
                                  SpatialUtils.DistanceToEdge(polygon, at.ToPoint2D()) <= settings.RoomMargin))
            {
                _roomChallenge = false;
                _challengerRoom = null;
                PublishSnapshot();
                return false;
            }

            if (!_roomChallenge || _challengerRoom != room)
            {
                _roomChallenge = true;
                _challengerRoom = room;
                _roomSince = now;
            }
            else if (now < _roomSince)
            {
                _roomSince = now;
            }

            if ((now - _roomSince).TotalSeconds < settings.RoomHold)
            {
                PublishSnapshot();
                return false;
            }

            Take(floor, room);
            return true;
        }
    }

    private void Take(Floor? floor, Room? room)
    {
        _held = true;
        _floor = floor;
        _room = room;
        _floorChallenge = false;
        _roomChallenge = false;
        _challengerFloor = null;
        _challengerRoom = null;
        PublishSnapshot();
    }

    private void PublishSnapshot()
    {
        var challenger = _floorChallenge
            ? _challengerFloor?.Name ?? _challengerFloor?.Id ?? "no floor"
            : _roomChallenge
                ? _challengerRoom?.Name ?? _challengerRoom?.Id ?? "no room"
                : null;
        var since = _floorChallenge
            ? _floorSince
            : _roomChallenge
                ? _roomSince
                : (DateTime?)null;
        _current = new Snapshot(_held, _floor, _room, challenger, since);
    }
}
