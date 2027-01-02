using ESPresense.Locators;
using ESPresense.Models;
using ESPresense.Services;
using MathNet.Spatial.Euclidean;
using Moq;

namespace ESPresense.Companion.Tests.Locators;

[TestFixture]
public class MultiFloorMultilateralizerTests
{
    private State _state;
    private ConfigLoader _configLoader;
    private string _configDir;
    private NodeTelemetryStore _nodeTelemetryStore;
    private Mock<IMqttCoordinator> _mockMqttCoordinator;

    [SetUp]
    public async Task Setup()
    {
        _mockMqttCoordinator = new Mock<IMqttCoordinator>();
        _configDir = Path.Combine(TestContext.CurrentContext.WorkDirectory, "cfg", Guid.NewGuid().ToString());
        Directory.CreateDirectory(_configDir);

        // Without a config file the loader installs the example, whose floors would mix with the test's
        await File.WriteAllTextAsync(Path.Combine(_configDir, "config.yaml"), "floors: []\n");
        _configLoader = new ConfigLoader(_configDir);
        await _configLoader.LoadAsync(); // the constructor no longer loads
        _nodeTelemetryStore = new NodeTelemetryStore(_mockMqttCoordinator.Object);
        _state = new State(_configLoader, _nodeTelemetryStore);
    }

    [TearDown]
    public async Task TearDown()
    {
        if (_configLoader != null)
        {
            await _configLoader.StopAsync(CancellationToken.None);
            _configLoader.Dispose();
        }

        if (Directory.Exists(_configDir))
        {
            try
            {
                Directory.Delete(_configDir, true);
            }
            catch
            {
                // Ignore cleanup errors
            }
        }
    }

    private Floor CreateTestFloor(string id, double[] min, double[] max, params ConfigRoom[] rooms)
    {
        var floor = new Floor();
        var configFloor = new ConfigFloor
        {
            Id = id,
            Name = id,
            Bounds = new[] { min, max },
            Rooms = rooms
        };

        floor.Update(_configLoader.Config!, configFloor);
        _state.Floors[floor.Id] = floor;
        return floor;
    }

    private static ConfigRoom CreateRoom(string name, double[][] points)
    {
        return new ConfigRoom
        {
            Name = name,
            Points = points
        };
    }

    private Node CreateTestNode(string id, string? name, Point3D location, params Floor[] floors)
    {
        var node = new Node(id, NodeSourceType.Config);
        var configNode = new ConfigNode
        {
            Id = id,
            Name = name,
            Point = new[] { location.X, location.Y, location.Z }
        };

        node.Update(_configLoader.Config!, configNode, floors);
        _state.Nodes[id] = node;
        return node;
    }

    private static Device CreateDeviceWithNode(Node node, double distance)
    {
        var device = new Device("test-device", null, TimeSpan.FromSeconds(30));
        device.Nodes[node.Id] = new DeviceToNode(device, node)
        {
            Distance = distance,
            LastHit = DateTime.UtcNow
        };

        return device;
    }

    private static readonly double[][] Square = { new[] { 0.0, 0.0 }, new[] { 4.0, 0.0 }, new[] { 4.0, 4.0 }, new[] { 0.0, 4.0 } };

    private (Floor ground, Floor upstairs) CreateTwoFloors()
    {
        var ground = CreateTestFloor("ground", new[] { -1.0, -1.0, 0.0 }, new[] { 5.0, 5.0, 3.0 }, CreateRoom("Kitchen", Square));
        var upstairs = CreateTestFloor("upstairs", new[] { -1.0, -1.0, 3.0 }, new[] { 5.0, 5.0, 6.0 }, CreateRoom("Bedroom", Square));
        return (ground, upstairs);
    }

    private (bool moved, Scenario scenario) LocateAt(Point3D location, params Floor[] floors)
    {
        // Four zero-range nodes at one spot pin the solve there for these floor-assignment tests.
        var node = CreateTestNode("node1", "Node 1", location, floors);
        var device = CreateDeviceWithNode(node, 0.0);
        for (var i = 2; i <= 4; i++)
        {
            var other = CreateTestNode($"node{i}", $"Node {i}", location, floors);
            device.Nodes[other.Id] = new DeviceToNode(device, other) { Distance = 0.0, LastHit = DateTime.UtcNow };
        }
        var locator = new MultiFloorMultilateralizer(device, _state);
        // Confidence starts low so the solve is seeded at the nodes, not the origin
        var scenario = new Scenario(_configLoader.Config, locator, "MultiFloor") { Confidence = 0 };
        return (locator.Locate(scenario), scenario);
    }

    // The first fix seeds the Kalman filter, which then only creeps towards later ones, so a fix
    // seeded from the origin shows every device starting at 0,0,0 and sliding into place
    [TestCase(5)]
    [TestCase(4)]
    public void Locate_FirstFix_DoesNotStartFromTheOrigin(int heard)
    {
        var floor = CreateTestFloor("first", new double[] { -20, -20, 0 }, new double[] { 40, 40, 3 });
        var truth = new Point3D(14, 9, 1);
        var device = new Device("test-device", null, TimeSpan.FromSeconds(30));
        var at = new[] { new Point3D(12, 7, 1), new Point3D(17, 8, 2), new Point3D(13, 13, 1), new Point3D(19, 12, 1.5), new Point3D(10, 10, 0.5) };
        foreach (var (location, i) in at.Take(heard).Select((l, i) => (l, i)))
        {
            var node = CreateTestNode($"n{i}", $"n{i}", location, floor);
            device.Nodes[node.Id] = new DeviceToNode(device, node) { Distance = truth.DistanceTo(location), LastHit = DateTime.UtcNow };
        }
        var scenario = new Scenario(_configLoader.Config, new MultiFloorMultilateralizer(device, _state), "MultiFloor");

        scenario.Locate();

        Assert.That(scenario.Location.DistanceTo(truth), Is.LessThan(0.2));
        Assert.That(scenario.Scale, Is.EqualTo(1).Within(0.01));
    }

    private (Scenario scenario, Point3D nearNode, Point3D fartherConsensus) LocateConflictingRanges(double? nearVariance)
    {
        var floor = CreateTestFloor("first", new[] { -2.0, -8.0, 0.0 }, new[] { 16.0, 8.0, 4.0 });
        var nearNode = new Point3D(0, 0, 1);
        var fartherConsensus = new Point3D(4, 0, 1);
        var device = new Device("test-device", null, TimeSpan.FromSeconds(30));
        var nearest = CreateTestNode("near", "Near", nearNode, floor);
        device.Nodes[nearest.Id] = new DeviceToNode(device, nearest)
        {
            Distance = 1,
            DistVar = nearVariance,
            LastHit = DateTime.UtcNow
        };

        // These longer ranges agree on a position four metres from the near node. They cannot
        // all agree with its one-metre reading, so the solver has to weigh conflicting evidence.
        var fartherNodes = new[]
        {
            new Point3D(8, 0, 1), new Point3D(6, 4, 1), new Point3D(6, -4, 1),
            new Point3D(8, 3, 2), new Point3D(8, -3, 0), new Point3D(10, 0, 2),
            new Point3D(10, 3, 0), new Point3D(10, -3, 2), new Point3D(12, 0, 1),
            new Point3D(12, 4, 2), new Point3D(12, -4, 0), new Point3D(14, 0, 2),
            new Point3D(14, 3, 0)
        };
        foreach (var (position, i) in fartherNodes.Select((position, i) => (position, i)))
        {
            var node = CreateTestNode($"far-{i}", $"Far {i}", position, floor);
            device.Nodes[node.Id] = new DeviceToNode(device, node)
            {
                Distance = position.DistanceTo(fartherConsensus),
                DistVar = 0.25,
                LastHit = DateTime.UtcNow
            };
        }

        var scenario = new Scenario(_configLoader.Config, new MultiFloorMultilateralizer(device, _state), "MultiFloor");
        scenario.Locate();
        Assert.That(scenario.Trace?.Outcome, Is.EqualTo(LocatorOutcome.Solved));
        return (scenario, nearNode, fartherConsensus);
    }

    [TestCase(null)]
    [TestCase(0.0)]
    [TestCase(0.25)]
    public void Locate_CloseReading_IsNotOverwhelmedByFartherConflictingRanges(double? variance)
    {
        var (scenario, nearNode, _) = LocateConflictingRanges(variance);

        // Check the raw physical fit: smoothing and a fitted scale must not hide a large miss.
        var range = scenario.Fit.DistanceTo(nearNode);
        Assert.That(range, Is.InRange(0.75, 1.7),
            "The close range should constrain the fit without snapping the device onto the node");
        Assert.That(scenario.Error, Is.Not.Null);
        Assert.That(double.IsFinite(scenario.Error!.Value), Is.True);
        Assert.That(double.IsFinite(scenario.Scale!.Value), Is.True);
    }

    [Test]
    public void Locate_UnstableCloseReading_DoesNotOverrideConsistentFartherRanges()
    {
        // A standard deviation of ten metres makes this one-metre reading weak evidence.
        var (scenario, nearNode, fartherConsensus) = LocateConflictingRanges(100);

        Assert.That(scenario.Fit.DistanceTo(fartherConsensus), Is.LessThan(0.8));
        Assert.That(scenario.Fit.DistanceTo(nearNode), Is.GreaterThan(3),
            "Proximity alone must not force an unreliable close reading onto its range circle");
    }

    [TestCase(0)]
    [TestCase(1)]
    [TestCase(2)]
    [TestCase(3)]
    public void Locate_FewerThanFourNodes_PreservesLastPositionWithoutANewFix(int count)
    {
        var (ground, upstairs) = CreateTwoFloors();
        var device = new Device("test-device", null, TimeSpan.FromSeconds(30));
        var lastHit = DateTime.UtcNow.AddSeconds(-1);
        for (var i = 0; i < count; i++)
        {
            var node = CreateTestNode($"node{i}", null, new Point3D(i, i, 1), ground, upstairs);
            device.Nodes[node.Id] = new DeviceToNode(device, node) { Distance = 40, LastHit = lastHit };
        }
        var locator = new MultiFloorMultilateralizer(device, _state);
        var room = ground.Rooms.Values.Single();
        var scenario = new Scenario(_configLoader.Config, locator, "MultiFloor") { Confidence = 100, Floor = ground, Room = room };
        var previous = new Point3D(2, 2, 1);
        scenario.ResetLocation(previous);

        var moved = locator.Locate(scenario);

        Assert.That(moved, Is.False);
        Assert.That(scenario.Confidence, Is.EqualTo(0));
        Assert.That(scenario.Room, Is.SameAs(room));
        Assert.That(scenario.Floor, Is.SameAs(ground));
        Assert.That(scenario.Location, Is.EqualTo(previous));
        Assert.That(scenario.Fixes, Is.EqualTo(count));
        Assert.That(scenario.LastHit, Is.EqualTo(count == 0 ? (DateTime?)null : lastHit));
        Assert.That(scenario.Minimum, Is.EqualTo(count == 0 ? (double?)null : 40));
        Assert.That(scenario.Trace!.Outcome, Is.EqualTo(LocatorOutcome.NoFix));
    }

    [Test]
    public void Locate_AssignsFloorOfContainingRoom()
    {
        var (ground, upstairs) = CreateTwoFloors();

        var (moved, scenario) = LocateAt(new Point3D(2, 2, 4.5), ground, upstairs);

        Assert.That(moved, Is.True);
        Assert.That(scenario.Floor, Is.EqualTo(upstairs));
        Assert.That(scenario.Room?.Name, Is.EqualTo("Bedroom"));
    }

    [Test]
    public void Locate_AssignsFloorEvenOutsideAllRooms()
    {
        var (ground, upstairs) = CreateTwoFloors();

        var (_, scenario) = LocateAt(new Point3D(-2, -2, 1.0), ground, upstairs);

        Assert.That(scenario.Floor, Is.EqualTo(ground));
        Assert.That(scenario.Room, Is.Null);
    }

    [Test]
    public void Locate_JustOutsideARoom_GetsThatRoom()
    {
        var (ground, upstairs) = CreateTwoFloors();

        var (_, scenario) = LocateAt(new Point3D(-0.5, -0.5, 1.0), ground, upstairs);

        Assert.That(scenario.Floor, Is.EqualTo(ground));
        Assert.That(scenario.Room?.Name, Is.EqualTo("Kitchen"));
    }

    [Test]
    public void Locate_BelowLowestFloor_SnapsToNearestFloor()
    {
        var (ground, upstairs) = CreateTwoFloors();

        var (_, scenario) = LocateAt(new Point3D(2, 2, -0.8), ground, upstairs);

        Assert.That(scenario.Floor, Is.EqualTo(ground));
        Assert.That(scenario.Room?.Name, Is.EqualTo("Kitchen"));
    }

    [Test]
    public void Locate_AboveHighestFloor_SnapsToNearestFloor()
    {
        var (ground, upstairs) = CreateTwoFloors();

        var (_, scenario) = LocateAt(new Point3D(2, 2, 7.0), ground, upstairs);

        Assert.That(scenario.Floor, Is.EqualTo(upstairs));
        Assert.That(scenario.Room?.Name, Is.EqualTo("Bedroom"));
    }

    [Test]
    public void Locate_SingleStoryWing_DoesNotFloatIntoSecondFloorOrUnderground()
    {
        // Two-story main house (x=[0..18]) with a single-story east wing (x=[18..32], z=[0..2.5]).
        // Nodes are nearly coplanar on z=0.9 with +1.5m positive distance bias so an UNCONSTRAINED
        // 3D solver drifts vertically into z > 2.5 (air above east wing) or z < 0 (underground) to
        // absorb the extra distance. Floor-volume bounds must clamp Fit inside [0..2.5] and scale in [0.5..1.5].
        var first = CreateTestFloor(
            "first",
            new[] { 0.0, 0.0, 0.0 },
            new[] { 32.0, 11.4, 2.5 },
            CreateRoom("Kitchen", new[] { new[] { 10.0, 0.8 }, new[] { 17.6, 0.8 }, new[] { 17.6, 7.4 }, new[] { 10.0, 7.4 } }),
            CreateRoom("Media Room", new[] { new[] { 19.8, 0.8 }, new[] { 24.0, 0.8 }, new[] { 24.0, 8.0 }, new[] { 19.8, 8.0 } })
        );
        var second = CreateTestFloor(
            "second",
            new[] { 0.0, 0.0, 2.5 },
            new[] { 18.0, 11.3, 6.0 },
            CreateRoom("Primary Suite", new[] { new[] { 10.3, 1.9 }, new[] { 17.6, 1.9 }, new[] { 17.6, 10.9 }, new[] { 10.3, 10.9 } })
        );

        var truth = new Point3D(26.0, 5.0, 1.0);
        var device = new Device("justin", null, TimeSpan.FromSeconds(30));
        var placements = new (string id, Point3D pt, double extraDist)[]
        {
            ("wing_sw", new Point3D(24.0, 3.0, 0.90), 2.2),
            ("wing_se", new Point3D(28.0, 3.0, 0.90), 2.2),
            ("wing_nw", new Point3D(24.0, 7.0, 0.90), 2.2),
            ("wing_ne", new Point3D(28.0, 7.0, 0.90), 2.2),
        };
        foreach (var (id, pt, extraDist) in placements)
        {
            var node = CreateTestNode(id, id, pt, first);
            device.Nodes[id] = new DeviceToNode(device, node)
            {
                Distance = truth.DistanceTo(pt) + extraDist,
                LastHit = DateTime.UtcNow
            };
        }

        // Seed scenario in the empty air above the single-story wing (outside 2F's x<=18 box)
        var locator = new MultiFloorMultilateralizer(device, _state);
        var scenario = new Scenario(_configLoader.Config, locator, "MultiFloor") { Confidence = 70 };
        scenario.ResetLocation(new Point3D(26.0, 5.0, 5.0));

        locator.Locate(scenario);

        Assert.That(scenario.Fit.Z, Is.GreaterThanOrEqualTo(0.0).And.LessThanOrEqualTo(2.5),
            $"Fit drifted outside single-story wing bounds: {scenario.Fit}");
        Assert.That(scenario.Fit.X, Is.GreaterThanOrEqualTo(18.0).And.LessThanOrEqualTo(32.0),
            $"Fit drifted out of east wing: {scenario.Fit}");
        Assert.That(scenario.Scale, Is.GreaterThanOrEqualTo(0.5).And.LessThanOrEqualTo(1.5),
            $"Scale escaped [0.5, 1.5]: {scenario.Scale}");
    }

    [Test]
    public void Locate_DistanceGaussianWeighting_InvariantWhenDistantNodeExpires()
    {
        var weighting = ESPresense.Weighting.WeightingFactory.Create(new ConfigWeighting
        {
            Algorithm = "distance_gaussian",
            Props = new Dictionary<string, double> { ["sigma"] = 3.0 }
        });

        var closeWithEight = weighting.Get(0, 8, 2.0);
        var secondWithEight = weighting.Get(1, 8, 5.5);
        var closeWithFive = weighting.Get(0, 5, 2.0);
        var secondWithFive = weighting.Get(1, 5, 5.5);
        var farNode = weighting.Get(4, 5, 12.0);

        Assert.That(closeWithEight, Is.EqualTo(closeWithFive).Within(1e-9));
        Assert.That(secondWithEight, Is.EqualTo(secondWithFive).Within(1e-9));
        Assert.That(closeWithEight, Is.GreaterThan(secondWithEight * 3.0));
        Assert.That(farNode, Is.LessThan(0.005));
    }

    [Test]
    public void DistanceGaussianWeighting_EdgeCases_HandledSafely()
    {
        var invalidSigma = ESPresense.Weighting.WeightingFactory.Create(new ConfigWeighting
        {
            Algorithm = "DISTANCE_GAUSSIAN",
            Props = new Dictionary<string, double> { ["sigma"] = -2.0 }
        });
        var zeroSigma = ESPresense.Weighting.WeightingFactory.Create(new ConfigWeighting
        {
            Algorithm = "distance_gaussian",
            Props = new Dictionary<string, double> { ["sigma"] = 0.0 }
        });
        var defaultSigma = ESPresense.Weighting.WeightingFactory.Create(new ConfigWeighting
        {
            Algorithm = "distance_gaussian"
        });

        // Non-positive sigma falls back to default (3.0m)
        Assert.That(invalidSigma.Get(0, 5, 3.0), Is.EqualTo(defaultSigma.Get(0, 5, 3.0)).Within(1e-9));
        Assert.That(zeroSigma.Get(0, 5, 3.0), Is.EqualTo(defaultSigma.Get(0, 5, 3.0)).Within(1e-9));
        Assert.That(defaultSigma.Get(0, 5, 3.0), Is.EqualTo(Math.Exp(-0.5)).Within(1e-9));

        // Negative distance clamps to 0 (weight 1.0); NaN/Infinity returns 0.0
        Assert.That(defaultSigma.Get(0, 5, -1.0), Is.EqualTo(1.0).Within(1e-9));
        Assert.That(defaultSigma.Get(0, 5, double.NaN), Is.EqualTo(0.0));
        Assert.That(defaultSigma.Get(0, 5, double.PositiveInfinity), Is.EqualTo(0.0));
    }

    [Test]
    public void Locate_DistanceGaussianWeighting_UnderflowFallsBackToUniformWeights()
    {
        // Regression test: if a user switches to distance_gaussian with small sigma (e.g. 0.25 from
        // rank-gaussian config) and all readings are >10m, exp(-0.5*(d/0.25)^2) underflows to 0.0.
        // Without uniform fallback, objective loss becomes identically 0 at initialGuess!
        var floor = CreateTestFloor("first", new[] { 0.0, 0.0, 0.0 }, new[] { 30.0, 30.0, 3.0 });
        _state.Config!.Locators = new ConfigLocators
        {
            MultiFloor = new MultiFloorConfig
            {
                Enabled = true,
                Weighting = new ConfigWeighting
                {
                    Algorithm = "distance_gaussian",
                    Props = new Dictionary<string, double> { ["sigma"] = 0.25 }
                }
            }
        };

        var truth = new Point3D(15.0, 15.0, 1.0);
        var device = new Device("far-device", null, TimeSpan.FromSeconds(30));
        var corners = new[]
        {
            new Point3D(1.0, 1.0, 0.5),
            new Point3D(29.0, 1.0, 1.5),
            new Point3D(1.0, 29.0, 1.5),
            new Point3D(29.0, 29.0, 0.5),
        };
        for (var i = 0; i < corners.Length; i++)
        {
            var node = CreateTestNode($"c{i}", $"c{i}", corners[i], floor);
            device.Nodes[node.Id] = new DeviceToNode(device, node)
            {
                Distance = truth.DistanceTo(corners[i]), // ~19.8m each -> underflows to 0.0 at sigma=0.25
                LastHit = DateTime.UtcNow
            };
        }

        var locator = new MultiFloorMultilateralizer(device, _state);
        var scenario = new Scenario(_state.Config, locator, "MultiFloor") { Confidence = 80 };
        scenario.ResetLocation(new Point3D(3.0, 3.0, 1.0)); // Far from truth

        locator.Locate(scenario);

        Assert.That(scenario.Fit.DistanceTo(truth), Is.LessThan(0.5),
            $"Underflowed weights left solver stuck at initialGuess instead of solving: {scenario.Fit}");
    }

    [Test]
    public void Locate_SeededInWrongFloorMirror_EscapesToCloserFloor()
    {
        // Slab gap between ground [0..2.5] and upstairs [4.0..6.5] creates a high bounds-penalty
        // barrier between floors. Without multi-start, a Nelder-Mead simplex seeded deep inside
        // upstairs [4.0..6.5] gets trapped in the upstairs local minimum instead of crossing the barrier.
        var ground = CreateTestFloor("ground", new[] { -1.0, -1.0, 0.0 }, new[] { 5.0, 5.0, 2.5 }, CreateRoom("Kitchen", Square));
        var upstairs = CreateTestFloor("upstairs", new[] { -1.0, -1.0, 4.0 }, new[] { 5.0, 5.0, 6.5 }, CreateRoom("Bedroom", Square));
        var truth = new Point3D(2.0, 2.0, 1.0);
        var device = new Device("test-device", null, TimeSpan.FromSeconds(30));

        var placements = new (string id, Point3D pt, Floor fl)[]
        {
            ("g1", new Point3D(0.5, 0.5, 1.0), ground),
            ("g2", new Point3D(3.5, 0.5, 1.0), ground),
            ("g3", new Point3D(0.5, 3.5, 1.0), ground),
            ("g4", new Point3D(3.5, 3.5, 1.0), ground),
            ("u1", new Point3D(2.0, 2.0, 5.5), upstairs),
        };
        foreach (var (id, pt, fl) in placements)
        {
            var node = CreateTestNode(id, id, pt, fl);
            device.Nodes[id] = new DeviceToNode(device, node)
            {
                Distance = truth.DistanceTo(pt),
                LastHit = DateTime.UtcNow
            };
        }

        var locator = new MultiFloorMultilateralizer(device, _state);
        // Use a high-velocity, low-measurement-noise Kalman filter so the 1 ms gap between
        // ResetLocation and Locate in a unit test does not throttle the floor jump.
        var scenario = new Scenario(
            _configLoader.Config,
            locator,
            "MultiFloor",
            new KalmanFilterSettings(1.0, 0.01, 10000.0))
        {
            Confidence = 80
        };
        scenario.ResetLocation(new Point3D(2.0, 2.0, 5.5)); // Seeded deep on upstairs floor across slab barrier

        locator.Locate(scenario);

        Assert.That(scenario.Fit.DistanceTo(truth), Is.LessThan(0.25),
            $"Multi-start failed to escape upstairs mirror basin across slab barrier: {scenario.Fit}");
        Assert.That(scenario.Floor, Is.EqualTo(ground));
        Assert.That(scenario.Room?.Name, Is.EqualTo("Kitchen"));
    }

    [Test]
    public void Locate_BoundaryAndOvershootOverSingleStoryWing_StaysOnFirstFloor()
    {
        // First floor extends to x=32; second floor only covers x=[0..18] at z=[2.5..6.0].
        // Test BOTH:
        // 1) A point at (28, 4, 2.5) OUTSIDE all rooms on the shared z=2.5 plane (where z-only
        //    FindFloorsAt could arbitrarily pick 'second', while 3D FindFloorsContaining only picks 'first').
        // 2) A slight vertical Kalman overshoot at (21, 4, 2.55) 5cm above first floor's single-story wing
        //    (outside all boxes, where 3D FindNearestFloors picks 'first' at 0.05m instead of 'second' at 3.0m).
        var second = CreateTestFloor(
            "second",
            new[] { 0.0, 0.0, 2.5 },
            new[] { 18.0, 12.0, 6.0 },
            CreateRoom("Upstairs", new[] { new[] { 0.0, 0.0 }, new[] { 18.0, 0.0 }, new[] { 18.0, 12.0 }, new[] { 0.0, 12.0 } })
        );
        var first = CreateTestFloor(
            "first",
            new[] { 0.0, 0.0, 0.0 },
            new[] { 32.0, 12.0, 2.5 },
            CreateRoom("Media Room", new[] { new[] { 19.0, 0.0 }, new[] { 25.0, 0.0 }, new[] { 25.0, 8.0 }, new[] { 19.0, 8.0 } })
        );

        var (_, boundaryScenario) = LocateAt(new Point3D(28.0, 4.0, 2.5), first, second);
        Assert.That(boundaryScenario.Floor, Is.EqualTo(first));
        Assert.That(boundaryScenario.Room, Is.Null);

        var overshootFloors = ESPresense.Utils.SpatialUtils.FindFloorsContaining(new Point3D(21.0, 4.0, 2.55), new[] { second, first });
        Assert.That(overshootFloors, Is.Empty);
        var nearestFloors = ESPresense.Utils.SpatialUtils.FindNearestFloors(new Point3D(21.0, 4.0, 2.55), new[] { second, first });
        Assert.That(nearestFloors, Is.EqualTo(new[] { first }));

        // Deterministic ordering on shared interior boundary (both floors match, lower minZ first)
        var sharedBoundaryFloors = ESPresense.Utils.SpatialUtils.FindFloorsContaining(new Point3D(10.0, 4.0, 2.5), new[] { second, first });
        Assert.That(sharedBoundaryFloors, Is.EqualTo(new[] { first, second }));
    }

    [Test]
    public void Locate_WithDistanceGaussianWeighting_StableWhenDistantNodeExpires()
    {
        var floor = CreateTestFloor("first", new[] { 0.0, 0.0, 0.0 }, new[] { 32.0, 12.0, 3.0 });
        var truth = new Point3D(5.0, 8.0, 1.0);

        // Configure distance_gaussian weighting
        _state.Config!.Locators = new ConfigLocators
        {
            MultiFloor = new MultiFloorConfig
            {
                Enabled = true,
                Weighting = new ConfigWeighting
                {
                    Algorithm = "distance_gaussian",
                    Props = new Dictionary<string, double> { ["sigma"] = 3.0 }
                }
            }
        };

        var device = new Device("garrett", null, TimeSpan.FromSeconds(30));
        var closeAndMid = new (string id, Point3D pt, double bias)[]
        {
            ("n1", new Point3D(4.8, 8.4, 1.2), 0.0),
            ("n2", new Point3D(6.3, 10.3, 0.5), 0.1),
            ("n3", new Point3D(7.7, 4.8, 0.5), -0.1),
            ("n4", new Point3D(11.2, 8.8, 0.6), 0.2),
            ("n5", new Point3D(12.4, 3.1, 0.9), 0.8),
        };
        foreach (var (id, pt, bias) in closeAndMid)
        {
            var node = CreateTestNode(id, id, pt, floor);
            device.Nodes[id] = new DeviceToNode(device, node)
            {
                Distance = Math.Max(0.1, truth.DistanceTo(pt) + bias),
                LastHit = DateTime.UtcNow
            };
        }

        // Solve with 5 nodes
        var locator = new MultiFloorMultilateralizer(device, _state);
        var scenario5 = new Scenario(_state.Config, locator, "MultiFloor") { Confidence = 0 };
        locator.Locate(scenario5);

        // Add 3 noisy distant nodes across the house (12–25m away) and re-solve
        var farNodes = new (string id, Point3D pt, double dist)[]
        {
            ("far1", new Point3D(20.1, 4.9, 0.9), 13.5),
            ("far2", new Point3D(26.0, 6.0, 1.0), 17.0),
            ("far3", new Point3D(31.0, 6.3, 1.2), 21.0),
        };
        foreach (var (id, pt, dist) in farNodes)
        {
            var node = CreateTestNode(id, id, pt, floor);
            device.Nodes[id] = new DeviceToNode(device, node)
            {
                Distance = dist,
                LastHit = DateTime.UtcNow
            };
        }

        var scenario8 = new Scenario(_state.Config, locator, "MultiFloor") { Confidence = 0 };
        locator.Locate(scenario8);

        // Physical-distance Gaussian assigns ~0 weight to >13m nodes, so adding/expiring them barely moves Fit
        Assert.That(scenario8.Fit.DistanceTo(scenario5.Fit), Is.LessThan(0.15),
            $"Fit shifted too much when distant nodes appeared/expired: 5-node={scenario5.Fit}, 8-node={scenario8.Fit}");
    }
}
