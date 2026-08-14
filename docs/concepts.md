# Core concepts

The package has one short numerical pipeline:

```text
time + positions -> load field -> solver projection -> response -> sensors
```

- The caller owns `time` and `positions`, normally configured once with
  `set_time_axis` and `set_position_axis`.
- A load only generates a force field on those axes.
- A system supplies matrices and maps physical positions to its generalized
  coordinates.
- The solver performs the load projection, including modal projection for the
  finite-element beam.

Array conventions remain explicit:

| Quantity | Shape |
| --- | --- |
| Physical load field | `(position, time)` |
| Generalized force and response | `(DOF, time)` |
| Sensor signal | `(sensor, time)` |
| Dataset signal | `(sample, sensor, time)` |
| Mode shapes | `(mode, position)` |

For MDOF systems, `positions` must be all integer DOF indices in order. For the
beam, positions are physical coordinates along its span.

Dataset samples receive deterministic seeds derived from the dataset seed and
sample index. This keeps results independent of worker count.

Dataset generation does not mutate a template system. For every sample,
DynaResp creates one seeded `Trial`, calls `system_builder(trial)`, calls
`load_builder(trial)`, and then simulates those returned objects with the
supplied sensors.
