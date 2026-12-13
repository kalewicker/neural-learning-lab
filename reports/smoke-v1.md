# Development smoke v1

86 scalar behaviors, 8 paired tasks, cap 32. All predictions scored over 512 inputs. No training or locked tasks.

| Policy | Exact at cap | Mean capped first exact | Identified | Mean queries used | Mean table reads |
|---|---:|---:|---:|---:|---:|
| random | 8/8 | 4.000 | 8/8 | 4.250 | 304.1 |
| active | 8/8 | 2.500 | 8/8 | 2.875 | 150399.8 |

First exact agreement can precede unique identification. Reads count selection and filtering only. This small fixture checks instrumentation and does not establish an experimental effect.
