# Sensors API

Sensors extract a physical response at one system coordinate, then apply their
measurement effects in declaration order. The clean and measured channels are
both retained in simulation results.

```python
from dynaresp import sensors

sensor = sensors.Accelerometer(
    position=2.0,
    effects=[sensors.GaussianNoise(standard_deviation=0.01)],
)
```

See the [sensors guide](../guides/sensors.md) for coordinate behavior, effect
ordering, and reproducible noise.

## Shared interfaces

::: dynaresp.sensors.Sensor

::: dynaresp.sensors.MeasurementEffect

## Sensor types

::: dynaresp.sensors.Accelerometer

::: dynaresp.sensors.VelocitySensor

::: dynaresp.sensors.DisplacementSensor

## Measurement effects

::: dynaresp.sensors.GaussianNoise

::: dynaresp.sensors.Bias

::: dynaresp.sensors.Sensitivity

::: dynaresp.sensors.Clipping

::: dynaresp.sensors.Quantization

::: dynaresp.sensors.Dropout
