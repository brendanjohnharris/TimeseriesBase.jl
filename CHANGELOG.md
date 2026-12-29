# Changelog

All notable changes to TimeseriesBase.jl are documented here.

## [Unreleased]

### Changed
- `rectify`, `rectifytime`, `matchdim` and `regularize` now preserve rational lookups
  with a constant nonzero step, with or without units.
  The default lookup element type changes from `Float64` to `Rational`. For floating
  point, apply `float` to the lookup first.

## [v0.3.2]

### Fixed
- `centralderiv` again keeps the series name and floating-point element type and passes
  plain numbers to `grad` when the sampling period has units.
- `centraldiff` and `centralderiv` keep offset axes and sparse storage. Changing labels or
  metadata on the result no longer changes the input.
- `centraldiff` and `rightdiff` now copy repeated end samples, including in place.
- Central differences and derivatives no longer round large integers before subtraction.
  Since v0.3.1 a custom `grad` receives floating-point values for integer data.
- `centraldiff!` again accepts integer data along any regularly sampled dimension.
- `rectify` reads views correctly, returns an independent original lookup and keeps the
  lookup type when it skips a fit. It again accepts `Bool` and `Union{Missing, Float64}`
  lookups without missing values.
- `rectify` again accepts `extend = true` on arrays. A step that rounds to zero throws
  an `ArgumentError`.
- `rectify` and `regularize` accept an integer `dims`, e.g. `dims = 1`, for a single array.
  `regularize` also accepts it for several arrays.
- Since v0.3.1 `rectify(...; zero = true)` saves the original lookup under the plain
  dimension name, e.g. `:depth` in place of `Symbol("Dim{:depth}")`.
- `rectify` and `matchdim` now average integer and rational lookups before rounding.
  `rectify` throws a `DimensionMismatch` if paired values differ by more than half a sample.
- Up to v0.3.0, `matchdim` could pair samples many steps apart for steps shorter than
  `2 * 10^-tol`. Since v0.3.1 it caps the `10^-tol` crop margin at half a sample, so
  it can drop edge samples and pair different rows.
- `matchdim` and `rectify` now use the smallest median interval for that cap. When the
  cap applies, rounding no longer drops samples exactly half an interval from the edge.

## [v0.3.1]

### Added
- `relabel(A, dim => labels, ...)` replaces dimension lookups without moving data, detecting
  the new lookup's order from its values. `DimensionalData.set` reorders the data instead
  when the new values sort differently to the old lookup (DimensionalData 0.30), leaving
  labels attached to the wrong slices.
  `relabel` warns if two axes would have the same dimension name.

### Fixed
- `matchdim` almost never reported series that do not match, since its default tolerance was
  thousands of times the duration of the series. It now logs an error if a matched time lies more than one
  sampling period from an original. The returned series are unchanged.
- `centraldiff` of two samples returned the samples in reverse order. Both entries are now the
  second sample minus the first. `centralderiv` divides these values by the sampling period.
- `centraldiff` and `centralderiv` could overflow or throw for integer data. They now return
  floating point values. The in-place forms check that all results fit before writing any.
- `centraldiff` threw for a range or a missing endpoint. Fewer than two samples now give an
  `ArgumentError`.
- `rectify`, `rectifytime` and `matchdim` threw a `DimensionError` with `zero = true` if the
  lookup has units. For several arrays that do not start at zero, `rectify` also warned that
  they differ from the rectified values.
- `rectify` with `zero = true` saved a rounded or extended lookup in metadata. It now keeps
  each array's original lookup over the common range.
- `rectify` could reverse the data when the step overflowed the integer type of the lookup.
- `rectify` could throw a `DimensionMismatch` for slightly different lookups. It and `matchdim`
  now reject lookups in opposite directions.
- `matchdim` now throws an `ArgumentError` if the arrays share fewer than two points.
- `centralderiv!`, `leftderiv!` and `rightderiv!` on a unitful time axis threw a
  `DimensionError`; they now throw an `ArgumentError` suggesting the out-of-place form.
- `buffer` and `window` split a series of three or more dimensions by linear index, which gave the
  wrong samples and times. They now split it along time and keep the other dimensions whole.
- The `stitch` docstring was attached to an internal helper.
- Most docstring examples now run as doctests; exported aliases without a docstring gained one.

## [v0.3.0]

Breaking. `Dates` time indices are now supported across windowing, grid repair and IO.

### Breaking
- `delayembed`: the delay spacing is now `τ * step(x)`, not `τ * p * step(x)`. The skip
  `p` sits between embedded vectors, not within one, so the `:delay` lookup changes for
  any call with `p != 1`.
- `regularize`/`rectify`: `atol` defaults to `1e-6 * step` (previously a `~1e3 * eps`
  floor) and is converted to the lookup's own units, so `100u"ms"` and `0.1u"s"` mean the
  same thing on a lookup in seconds. The same input can yield a different grid.
- `stitch` preserves an instant (`DateTime`, `Date`) time index, continuing the calendar
  from the first series' own start. It previously returned elapsed `Period`s from an
  implicit origin, silently dropping the calendar and with it `groupby`, `months` and the
  instant selectors. Numeric and `Period` indices are unchanged.
- `rectify`, `rectifytime` and `matchdim` reject a `Dates` lookup with an `ArgumentError`
  pointing at `regularize`. Their tolerance model (significant figures of a decimal step)
  has no meaning on integer counts.

### Added
- `Dates` support for `buffer`, `window`, `delayembed`, `coarsegrain` and `regularize`,
  over `DateTime`, `Date` and `Period` time indices.
- `regularize` on a `Dates` lookup fits the grid on exact integer offsets and accepts
  `atol` as a `Period`. Its default tolerance is exact, since a `Dates` lookup carries no
  float jitter, and a fitted step below the lookup's resolution is rejected.
- TSV IO round trips a `Dates` time column: instants travel as ISO 8601 and periods as
  bare counts, with the type recorded in the header.
- A JLD2 extension. `loadtoolsarray` and `toolsarray_typemap` reconstruct stored arrays
  whose custom `@dim` types are absent, degrading to a generic `Dim{name}` carrying the
  same lookup rather than losing the whole array.
- Docstrings for the exported dimensions (`𝑡`, `𝑥`, `𝑦`, `𝑧`, `Var`, `Obs`, `𝑓`, `Log𝑓`,
  `Log10𝑓`).
- Test coverage for `Dates` across windowing, grid repair, `stitch`, TSV and JLD2; the IO
  paths previously had none.

### Changed
- `freqs`, `FreqIndex` and `TimeFreqIndex` accept any `FrequencyDim`, not only `𝑓`.
- `samplingrate` and `nyquist` return a `Unitful` rate for a `Dates` index (a `Day(1)`
  step gives `1/86400 s^-1`) and throw for a calendar period (`Year`, `Month`,
  `Quarter`), which has no fixed length; use `samplingperiod`.
- `regularize(...; zero = true)` on a `Dates` lookup returns a uniform-unit `Period`
  range: `zero = true` means elapsed time, which is a duration, not an instant.
- `Dates.Time` and mixed-unit `Period` lookups are rejected with a clear message rather
  than failing deep in the arithmetic.

### Fixed
- `ℬ!`/`ℒ!` no longer alias their argument in place (`circshift!(x, n)` on itself is
  invalid).
- The `ToolsArray{T}` conversion constructor preserves dims, name and metadata.
- `delayembed` on a `Period`-stepped series: the delay range used a literal `0` as its
  endpoint, where a `Period` is needed.
- TSV load no longer returns `Vector{Any}` data when the time column holds strings.
- Selectors accept an unformatted dimension.

## [v0.2.1]

### Added
- `regularize`: new method for resampling irregular time series onto a regular grid.
- `nyquist` exported from `Utils`.
- Docstrings for `ℬ`/`ℬ!` (backshift/lag operators).
- Expanded test coverage for `Utils`, `IO`, and `ToolsArrays`.

### Changed
- SciMLBase v3 compatibility.
- CI now runs on schedule and supports manual dispatch.
- `interlace` narrowed from `AbstractTimeseries` to `UnivariateTimeseries`; multidimensional inputs previously produced silently incorrect output.
- `loadmultidimensionaltimeseries` (TSV) now throws `ArgumentError` instead of silently returning `nothing`.
- Code formatted with Runic.

## [v0.2.0] — 2026-03-05

Breaking release for DimensionalData.jl v0.30 and Julia v1.12.

### Added
- `Dropdims` callable struct: wraps a function and automatically drops singleton dimensions from its result.
- `SciMLBaseExt`: ODE solutions with duplicate timesteps (e.g. from `SavingCallback`) are handled correctly; callback values are split from the main series and stored in solution metadata under `:callback_values`.
- `SpikeTrain`/`SpikeTimes` types re-added after earlier removal.

### Changed
- **Breaking:** TSV time-column header changed from `"time"` to `"𝑡"` to match the internal dimension name.
- Julia v1.12 compatibility fixes throughout (`IO.jl`, imports).
- Removed deprecated `index` call from DimensionalData.

## [v0.1.4] — 2025-09-17

### Added
- Logarithmic frequency dimension types (`LogFrequency` hierarchy) with full export.

## [v0.1.3] — 2025-09-07

### Added
- `SciMLBaseExt` extension for DifferentialEquations.jl integration.

## [v0.1.2] — 2025-09-01

### Fixed
- Export corrections and type deprecation warnings.

## [v0.1.1] — 2025-08-25

### Fixed
- `SpikeTrain` constructor.

## [v0.1.0] — 2025-08-21

Initial release. Core timeseries types and utilities extracted from TimeseriesTools.jl, including `Timeseries`, `SpikeTrain`, `IO`, and basic rectification.
