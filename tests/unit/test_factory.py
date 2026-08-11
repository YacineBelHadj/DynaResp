from __future__ import annotations

import numpy as np
import pytest

from dynaresp import (
    ComponentFactory,
    DatasetRecipe,
    Uniform,
    factory,
    loads,
    sensors,
    systems,
)


def test_factory_round_trips_a_complete_recipe() -> None:
    recipe = DatasetRecipe(
        system=systems.ShearBuilding([2.0, 1.0], [3.0, 1.0]),
        load=loads.WhiteNoise(dof=0, rms=2.0)
        + loads.Harmonic(dof=1, amplitude=1.0, frequency=2.0),
        sensors=[
            sensors.Accelerometer(
                position=0,
                effects=[sensors.Bias(0.1), sensors.GaussianNoise(snr_db=30.0)],
            )
        ],
        vary={"masses": Uniform(1.0, 3.0)},
        duration=1.0,
        sampling_rate=10.0,
    )

    rebuilt = factory.create_recipe(recipe.to_config())

    assert rebuilt.to_config() == recipe.to_config()
    np.testing.assert_array_equal(
        rebuilt.generate(n_samples=2, seed=7).signal,
        recipe.generate(n_samples=2, seed=7).signal,
    )


def test_factory_reconstructs_assembled_and_beam_systems() -> None:
    assembled = systems.MDOFSystem().attach_mass(
        name="floor",
        mass=10.0,
        stiffness=100.0,
        damping=2.0,
    )
    beam = systems.CantileverBeam(
        length=2.0,
        material="steel",
        section=("rectangular", 0.1, 0.02),
        damage=systems.Damage(position=1.0, severity=0.2),
    )

    rebuilt_assembled = factory.create_system(assembled.to_config())
    rebuilt_beam = factory.create_system(beam.to_config())

    np.testing.assert_array_equal(rebuilt_assembled.M, assembled.M)
    assert rebuilt_assembled.to_config() == assembled.to_config()
    assert rebuilt_beam.to_config() == beam.to_config()


def test_factory_reconstructs_registered_force_functions() -> None:
    def force(inputs: loads.ForceInput) -> np.ndarray:
        return np.ones((inputs.coordinates.size, inputs.time.size))

    load = loads.FunctionLoad(force, coordinates=[0.0, 1.0])
    component_factory = ComponentFactory()

    with pytest.raises(ValueError, match="not registered"):
        component_factory.create_load(load.to_config())

    component_factory.force_functions[load.function_name] = force
    rebuilt = component_factory.create_load(load.to_config())

    assert isinstance(rebuilt, loads.FunctionLoad)
    assert rebuilt.to_config() == load.to_config()


@pytest.mark.parametrize(
    "operation",
    [
        lambda: ComponentFactory().create_system({"type": "Unknown"}),
        lambda: ComponentFactory().create_load({}),
        lambda: ComponentFactory().create_variable(
            {"type": "callable", "name": "unavailable"}
        ),
    ],
)
def test_factory_reports_unsupported_configuration(operation: object) -> None:
    with pytest.raises((TypeError, ValueError)):
        operation()  # type: ignore[operator]
