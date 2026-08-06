import numpy as np
import pytest

from dynaresp import MDOF, Beam, Normal, Sensor, Study, Uniform, harmonic_force


def test_study_samples_eov_and_requested_model_outputs() -> None:
    def make_model(eov: dict[str, float]) -> MDOF:
        return MDOF(
            mass=[[2.0]],
            damping=[[0.2]],
            stiffness=[[eov["stiffness"]]],
        )

    def make_load(
        eov: dict[str, float],
        model: MDOF,
        time_dimension: np.ndarray,
    ) -> np.ndarray:
        return harmonic_force(
            time_dimension,
            space_dimension=model.space_dimension,
            dof=0,
            amplitude=eov["load"],
            frequency=2.0,
        )

    study = Study(
        model=make_model,
        load=make_load,
        sensors=[Sensor("acc", location=0)],
        variability={
            "stiffness": Uniform(80.0, 120.0),
            "load": Normal(10.0, 1.0),
        },
        duration=0.1,
        sample_rate=100.0,
        outputs=("natural_frequencies", "mode_shapes"),
    )

    dataset = study.generate(4, seed=7)

    assert dataset.measurements.shape == (4, 1, 10)
    assert dataset.time_dimension.shape == (10,)
    assert set(dataset.eov) == {"stiffness", "load"}
    assert dataset.eov["stiffness"].shape == (4,)
    assert np.all(dataset.eov["stiffness"] >= 80.0)
    assert np.all(dataset.eov["stiffness"] <= 120.0)
    assert dataset.natural_frequencies is not None
    assert dataset.natural_frequencies.shape == (4, 1)
    assert dataset.mode_shapes is not None
    assert dataset.mode_shapes.shape == (4, 1, 1)
    assert dataset.force is not None
    assert dataset.force.shape == (4, 1, 10)
    assert dataset.displacement is not None
    assert dataset.velocity is not None
    assert dataset.acceleration is not None
    assert dataset.mass is not None
    assert dataset.mass.shape == (4, 1, 1)
    assert dataset.damping is not None
    assert dataset.stiffness is not None
    assert dataset.model_types == ("MDOF",) * 4
    assert dataset.metadata["study"]["seed"] == 7


def test_study_seed_reproduces_every_sample() -> None:
    def sample_stiffness(rng: np.random.Generator) -> float:
        return float(rng.normal(100.0, 5.0))

    def make_model(eov: dict[str, float]) -> MDOF:
        return MDOF(
            mass=[[1.0]],
            damping=[[0.1]],
            stiffness=[[eov["stiffness"]]],
        )

    def make_load(
        eov: dict[str, float],
        model: MDOF,
        time_dimension: np.ndarray,
    ) -> np.ndarray:
        del eov
        return np.zeros((model.ndof, time_dimension.size))

    study = Study(
        model=make_model,
        load=make_load,
        sensors=[Sensor("dis", location=0)],
        variability={"stiffness": sample_stiffness},
        duration=0.05,
        sample_rate=100.0,
    )

    first = study.generate(3, seed=42)
    second = study.generate(3, seed=42)

    np.testing.assert_array_equal(first.eov["stiffness"], second.eov["stiffness"])
    np.testing.assert_array_equal(first.measurements, second.measurements)
    assert first.metadata["study"]["variability"]["stiffness"]["type"] == "custom"


def test_study_can_skip_memory_intensive_full_histories() -> None:
    study = Study(
        model=lambda eov: MDOF(
            mass=[[1.0]],
            damping=[[0.1]],
            stiffness=[[eov["stiffness"]]],
        ),
        load=lambda eov, model, times: np.zeros((model.ndof, times.size)),
        sensors=[],
        variability={"stiffness": Uniform(90.0, 110.0)},
        duration=0.05,
        sample_rate=100.0,
        record_full_response=False,
    )

    dataset = study.generate(2, seed=1)

    assert dataset.measurements.shape == (2, 0, 5)
    assert dataset.force is None
    assert dataset.mass is None


def _study_arguments() -> dict[str, object]:
    return {
        "model": lambda eov: MDOF(
            mass=[[1.0]],
            damping=[[0.1]],
            stiffness=[[100.0]],
        ),
        "load": lambda eov, model, times: np.zeros((model.ndof, times.size)),
        "sensors": [],
        "variability": {},
        "duration": 0.1,
        "sample_rate": 100.0,
    }


@pytest.mark.parametrize(
    ("overrides", "error", "message"),
    [
        ({"duration": 0.0}, ValueError, "duration"),
        ({"sample_rate": np.inf}, ValueError, "sample_rate"),
        ({"model": None}, TypeError, "callable"),
        ({"sensors": [object()]}, TypeError, "Sensor"),
        ({"variability": {"": Uniform(0.0, 1.0)}}, ValueError, "names"),
        ({"variability": {"invalid": object()}}, TypeError, "sample"),
        (
            {"outputs": ("mode_shapes", "mode_shapes")},
            ValueError,
            "duplicates",
        ),
        ({"outputs": ("invalid",)}, ValueError, "outputs"),
        ({"duration": 0.01, "sample_rate": 100.0}, ValueError, "two times"),
        ({"mode_shape_positions": []}, ValueError, "non-empty vector"),
        ({"mode_shape_positions": [np.nan]}, ValueError, "finite"),
    ],
)
def test_study_validates_configuration(
    overrides: dict[str, object],
    error: type[Exception],
    message: str,
) -> None:
    arguments = _study_arguments()
    arguments.update(overrides)

    with pytest.raises(error, match=message):
        Study(**arguments)


def test_study_reports_sampler_and_model_failures() -> None:
    invalid_sampler_arguments = _study_arguments()
    invalid_sampler_arguments["variability"] = {"invalid": lambda rng: np.nan}
    invalid_sampler = Study(**invalid_sampler_arguments)
    with pytest.raises(ValueError, match="failed to sample"):
        invalid_sampler.generate(1)

    invalid_model_arguments = _study_arguments()
    invalid_model_arguments["model"] = lambda eov: object()
    invalid_model = Study(**invalid_model_arguments)
    with pytest.raises(TypeError, match="must return"):
        invalid_model.generate(1)

    valid_study = Study(**_study_arguments())
    with pytest.raises(ValueError, match="positive integer"):
        valid_study.generate(0)


def test_study_records_beam_modes_and_model_metadata() -> None:
    study = Study(
        model=lambda eov: Beam(
            length=10.0,
            young_modulus=eov["young_modulus"],
            density=7_850.0,
            area=0.01,
            second_moment=1.0e-6,
            n_modes=2,
        ),
        load=lambda eov, model, times: np.zeros((model.ndof, times.size)),
        sensors=[Sensor("acc", location=5.0)],
        variability={"young_modulus": Uniform(190.0e9, 210.0e9)},
        duration=0.02,
        sample_rate=200.0,
        outputs=("natural_frequencies", "mode_shapes"),
        mode_shape_positions=np.array([0.0, 5.0, 10.0]),
    )

    dataset = study.generate(2, seed=4)

    assert dataset.mode_shapes is not None
    assert dataset.mode_shapes.shape == (2, 2, 3)
    assert dataset.mass is not None
    assert dataset.mass.shape == (2, 2, 2)
    assert dataset.model_types == ("Beam", "Beam")
    assert dataset.metadata["models"][0]["length"] == 10.0
