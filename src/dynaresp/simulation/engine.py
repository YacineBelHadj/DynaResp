"""Explicit linear structural simulation and preserved generating physics.

Time is expressed in seconds; all other values must use one consistent unit
system (the built-in examples use SI). Solver coordinates may be generalized,
while sensors and exact point loads are mapped through the structural system.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import linalg, signal

from dynaresp.axes import validate_positions, validate_time
from dynaresp.loads import Load, LoadHistory, PointForceComponent
from dynaresp.sensors import Sensor
from dynaresp.systems import StructuralSystem
from dynaresp.types import FloatArray


@dataclass(frozen=True)
class SimulationSpec:
    """Validated configuration for one simulation.

    Args:
        system: Structural strategy providing ``M``, ``C``, ``K`` and physical
            observation/force mappings.
        load: Excitation strategy evaluated on this specification's axes.
        sensors: Sensors in result-row order. An empty collection is valid.
        time: Strictly increasing, uniformly sampled seconds, shape
            ``(n_time,)`` with at least two samples.
        positions: Strictly increasing reporting and modal-output coordinates,
            shape ``(n_position,)``. Beam coordinates normally use metres;
            MDOF systems require all integer DOF indices.

    The dataclass is frozen. Sensor input is converted to a tuple, and both axes
    are defensively copied and made read-only so a specification can be reused.
    """

    system: StructuralSystem
    load: Load
    sensors: tuple[Sensor, ...]
    time: FloatArray
    positions: FloatArray

    def __post_init__(self) -> None:
        if not isinstance(self.system, StructuralSystem):
            raise TypeError("system must implement StructuralSystem")
        if not isinstance(self.load, Load):
            raise TypeError("load must implement Load")
        sensors = tuple(self.sensors)
        if any(not isinstance(sensor, Sensor) for sensor in sensors):
            raise TypeError("sensors must contain Sensor objects")
        time = validate_time(self.time)
        positions = validate_positions(self.positions)
        time.flags.writeable = False
        positions.flags.writeable = False
        object.__setattr__(self, "sensors", sensors)
        object.__setattr__(self, "time", time)
        object.__setattr__(self, "positions", positions)


@dataclass(frozen=True)
class SimulationResult:
    """Simulation outputs and the physics needed to interpret them.

    Args:
        time: Simulation time in seconds, shape ``(n_time,)``.
        positions: Reporting/modal positions, shape ``(n_position,)``.
        signal: Sensor measurements after effects, shape
            ``(n_sensor, n_time)`` in sensor declaration order.
        clean_signal: The same sensor rows before effects, shape
            ``(n_sensor, n_time)``.
        displacement: Generalized displacement, shape ``(ndof, n_time)``.
        velocity: Generalized velocity, shape ``(ndof, n_time)``.
        acceleration: Generalized acceleration, shape ``(ndof, n_time)``.
        force: Generalized force actually passed to the solver, shape
            ``(ndof, n_time)``.
        load_values: Complete load reporting raster, shape
            ``(n_position, n_time)``. Point forces are snapped here for display
            only; use ``force`` or ``point_forces`` for exact excitation.
        mass_matrix: Generalized mass matrix, shape ``(ndof, ndof)``.
        damping_matrix: Generalized damping matrix, shape ``(ndof, ndof)``.
        stiffness_matrix: Generalized stiffness matrix, shape ``(ndof, ndof)``.
        frequencies: Natural frequencies in hertz, shape ``(ndof,)``.
        mode_shapes: Physical mode shapes at ``positions``, shape
            ``(ndof, n_position)``.
        system_properties: JSON-compatible structural configuration.
        load_properties: JSON-compatible generated-load configuration.
        sensor_properties: Sensor configurations in measurement-row order.
        point_forces: Exact point-force trajectories. These, rather than their
            nearest-grid representation in ``load_values``, produce ``force``.

    With no sensors, ``signal`` and ``clean_signal`` have shape
    ``(0, n_time)``; the structural response and ground truth are still present.
    """

    time: FloatArray
    positions: FloatArray
    signal: FloatArray
    clean_signal: FloatArray
    displacement: FloatArray
    velocity: FloatArray
    acceleration: FloatArray
    force: FloatArray
    load_values: FloatArray
    mass_matrix: FloatArray
    damping_matrix: FloatArray
    stiffness_matrix: FloatArray
    frequencies: FloatArray
    mode_shapes: FloatArray
    system_properties: dict[str, object]
    load_properties: dict[str, object]
    sensor_properties: tuple[dict[str, object], ...]
    point_forces: tuple[PointForceComponent, ...] = ()


def _solve(
    system: StructuralSystem,
    force: FloatArray,
    time: FloatArray,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Solve the linear equations of motion with zero initial conditions.

    The second-order equation ``M u'' + C u' + K u = f`` is written as a
    first-order state-space system with state ``x = [u, u']``. Forces have
    shape ``(ndof, time)`` and are held constant between samples. The returned
    displacement, velocity, and acceleration arrays have the same shape. The
    solver shifts the time origin to zero; load generation and returned times
    retain the caller's absolute time values.
    """
    mass, damping, stiffness = system.matrices()
    ndof = system.ndof
    if mass.shape != (ndof, ndof):
        raise ValueError("system matrices must match system.ndof")
    if force.shape != (ndof, time.size):
        raise ValueError("generalized force must have shape (system.ndof, time)")

    identity = np.eye(ndof, dtype=np.float64)
    zeros = np.zeros((ndof, ndof), dtype=np.float64)
    mass_solved_stiffness = linalg.solve(mass, stiffness, assume_a="pos")
    mass_solved_damping = linalg.solve(mass, damping, assume_a="pos")
    inverse_mass = linalg.solve(mass, identity, assume_a="pos")
    state_matrix = np.block(
        [[zeros, identity], [-mass_solved_stiffness, -mass_solved_damping]]
    )
    input_matrix = np.vstack([zeros, inverse_mass])
    output_matrix = np.vstack(
        [
            np.hstack([identity, zeros]),
            np.hstack([zeros, identity]),
            np.hstack([-mass_solved_stiffness, -mass_solved_damping]),
        ]
    )
    direct_matrix = np.vstack([zeros, zeros, inverse_mass])
    state_space = signal.StateSpace(
        state_matrix,
        input_matrix,
        output_matrix,
        direct_matrix,
    )
    solver_time = np.asarray(time - time[0], dtype=np.float64)
    _, raw_output, _ = signal.lsim(
        state_space,
        U=force.T,
        T=solver_time,
        interp=False,
    )
    output = np.atleast_2d(np.asarray(raw_output, dtype=np.float64))
    return (
        output[:, :ndof].T,
        output[:, ndof : 2 * ndof].T,
        output[:, 2 * ndof :].T,
    )


def _project_load(
    system: StructuralSystem,
    history: LoadHistory,
) -> FloatArray:
    """Project distributed fields, then exact points, to generalized force.

    Only ``distributed_values`` is multiplied by the reporting-grid projection
    matrix. Active point components are then evaluated at their exact positions
    and added. ``history.values`` is deliberately not projected because it may
    contain nearest-grid copies of those points; using it would both double
    count them and make results depend on reporting-grid resolution.

    Moving components marked ``clip_outside`` use ``system.force_vector`` so a
    bounded system can return zero off-structure. Fixed components use
    ``observation_vector`` so an invalid location raises an error.
    """
    positions = history.positions
    projection = np.column_stack(
        [system.observation_vector(float(position)) for position in positions]
    )
    force = np.asarray(projection @ history.distributed_values, dtype=np.float64)
    for component in history.point_forces:
        exact_columns = np.flatnonzero(component.active)
        if exact_columns.size:
            vector = (
                system.force_vector
                if component.clip_outside
                else system.observation_vector
            )
            exact_projection = np.column_stack(
                [vector(float(component.positions[column])) for column in exact_columns]
            )
            force[:, exact_columns] += (
                exact_projection * component.values[exact_columns][None, :]
            )
    return force


def run_simulation(
    spec: SimulationSpec,
    *,
    seed: int | None = None,
    rng: np.random.Generator | None = None,
) -> SimulationResult:
    """Run an explicit specification without consulting process-wide axes.

    Args:
        spec: Validated system, load, sensors, and numerical axes.
        seed: Optional root seed for reproducible stochastic load and sensor
            effects.
        rng: Optional caller-owned NumPy generator. Its state is consumed. Pass
            either ``seed`` or ``rng``, never both.

    Returns:
        Structural states, clean and affected measurements, exact generalized
        force, reporting rasters, modal properties, and serialized metadata.

    Randomness is hierarchical: the root stream creates one independent load
    stream and one stream per sensor; each sensor creates one stream per effect.
    Thus a fixed ``spec`` and ``seed`` reproduce results without touching
    NumPy's global random state.

    Execution order is load generation, exact/distributed force projection,
    zero-initial-condition response solution, clean sensor sampling, then each
    sensor's effects in declaration order.
    """
    if not isinstance(spec, SimulationSpec):
        raise TypeError("spec must be a SimulationSpec")
    if rng is not None and seed is not None:
        raise ValueError("provide seed or rng, not both")
    if rng is not None and not isinstance(rng, np.random.Generator):
        raise TypeError("rng must be a numpy random Generator")
    resolved_rng = np.random.default_rng(seed) if rng is None else rng
    load_seed = int(resolved_rng.integers(0, np.iinfo(np.uint64).max, dtype=np.uint64))
    history = spec.load.generate(
        spec.time,
        spec.positions,
        seed=load_seed,
    )
    if not isinstance(history, LoadHistory):
        raise TypeError("load.generate must return a LoadHistory")
    if not np.array_equal(history.time, spec.time) or not np.array_equal(
        history.positions,
        spec.positions,
    ):
        raise ValueError("generated load history must preserve the specification axes")
    force = _project_load(spec.system, history)
    displacement, velocity, acceleration = _solve(spec.system, force, spec.time)
    responses = {
        "displacement": displacement,
        "velocity": velocity,
        "acceleration": acceleration,
    }

    clean_rows: list[FloatArray] = []
    measured_rows: list[FloatArray] = []
    sensor_seeds = resolved_rng.integers(
        0,
        np.iinfo(np.uint64).max,
        len(spec.sensors),
        dtype=np.uint64,
    )
    for sensor_item, sensor_seed in zip(spec.sensors, sensor_seeds, strict=True):
        clean = sensor_item.measure_clean(
            spec.system,
            responses[sensor_item.quantity],
        )
        measured = sensor_item.apply_effects(
            clean,
            np.random.default_rng(int(sensor_seed)),
        )
        clean_rows.append(clean)
        measured_rows.append(measured)

    empty = np.empty((0, spec.time.size), dtype=np.float64)
    clean_signal = np.stack(clean_rows) if clean_rows else empty.copy()
    measured_signal = np.stack(measured_rows) if measured_rows else empty.copy()
    mass, damping, stiffness = spec.system.matrices()
    modal = spec.system.modal_analysis(spec.positions)
    return SimulationResult(
        time=spec.time.copy(),
        positions=spec.positions.copy(),
        signal=np.asarray(measured_signal, dtype=np.float64),
        clean_signal=np.asarray(clean_signal, dtype=np.float64),
        displacement=displacement,
        velocity=velocity,
        acceleration=acceleration,
        force=force,
        load_values=history.values.copy(),
        mass_matrix=mass,
        damping_matrix=damping,
        stiffness_matrix=stiffness,
        frequencies=modal.frequencies_hz,
        mode_shapes=modal.mode_shapes,
        system_properties=spec.system.to_config(),
        load_properties=history.description,
        sensor_properties=tuple(item.to_config() for item in spec.sensors),
        point_forces=tuple(history.point_forces),
    )
