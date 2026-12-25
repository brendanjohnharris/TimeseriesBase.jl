module TimeSeries

export AbstractTimeseries,
    UnivariateTimeseries,
    MultivariateTimeseries,
    RegularTimeseries,
    UnivariateRegular, MultivariateRegular,
    IrregularTimeseries,
    TimeIndex, RegularIndex, RegularTimeIndex,
    IrregularIndex, IrregularTimeIndex,
    Timeseries, Timeseries,
    MultidimensionalIndex, MultidimensionalTimeseries,
    SpikeTrain, MultivariateSpikeTrain, UnivariateSpikeTrain

using ..ToolsArrays
using DimensionalData
import DimensionalData: Dimension, TimeDim

Timeseries(x::DimArray) = ToolsArray(x)

"""
    TimeIndex

A type alias for a tuple containing a time dimension and any number of other dimensions.
"""
const TimeIndex = Tuple{A, Vararg{Dimension}} where {A <: TimeDim}

"""
    AbstractTimeseries{T, N, B}

A type alias for an `AbstractToolsArray` (an [AbstractDimArray](https://rafaqz.github.io/DimensionalData.jl/stable/api/reference#DimensionalData.AbstractDimArray)) whose first dimension is a time dimension, such as [`𝑡`](@ref). [`times`](@ref `TimeseriesBase.Utils.times`) and the functions that use it need `𝑡` itself.
"""
const AbstractTimeseries = AbstractToolsArray{T, N, <:TimeIndex, B} where {T, N, B}

"""
    UnivariateTimeseries{T}

A type alias for a time series with one variable (a vector with only a time dimension, such as [`𝑡`](@ref)).
"""
const UnivariateTimeseries = AbstractTimeseries{T, 1} where {T}

"""
    MultivariateTimeseries{T}

A type alias for a multivariate time series (a matrix whose first dimension is a time dimension, such as [`𝑡`](@ref), and whose second dimension is arbitrary).
"""
const MultivariateTimeseries = AbstractTimeseries{T, 2} where {T}

"""
    Var

A DimensionalData.jl dimension representing the variables of a multivariate time series.
"""
Var

"""
    RegularIndex

A type alias for a regularly sampled dimension, wrapping an `AbstractRange`.
"""
const RegularIndex = Dimensions.Sampled{T, R} where {T, R <: AbstractRange}

"""
    RegularTimeIndex

A type alias for a tuple of dimensions containing a [`TimeIndex`](@ref) and any number of other dimensions.
"""
const RegularTimeIndex = Tuple{A, Vararg{Dimension}} where {A <: TimeDim{<:RegularIndex}}

"""
    RegularTimeseries{T, N, B}

A type alias for a regularly sampled time series.
"""
const RegularTimeseries = AbstractToolsArray{
    T, N, <:RegularTimeIndex,
    B,
} where {T, N, B}

# Each trailing dimension must be regular, but they need not share a lookup type: a
# shared `B` would reject e.g. `𝑥(1:3)` alongside `𝑦(1.0:3.0)`.
"""
    MultidimensionalIndex

A type alias for a tuple of dimensions whose time dimension and every other dimension are
regularly sampled (each a [`RegularIndex`](@ref)).
"""
const MultidimensionalIndex = Tuple{
    A,
    Vararg{Dimension{<:RegularIndex}},
} where {
    A <:
    TimeDim{<:RegularIndex},
}

"""
A multidimensional time series has a regular sampling over every dimension, time included; a one-dimensional time series can be thought of as a field over an even grid in 1 dimension that fluctuates over time.
"""
const MultidimensionalTimeseries = AbstractToolsArray{
    T, N, <:MultidimensionalIndex,
    B,
} where {T, N, B}

"""
    IrregularIndex

A type alias for a sampled dimension, regular or not, wrapping an `AbstractVector`.
"""
const IrregularIndex = Dimensions.Sampled{T, R} where {T, R <: AbstractVector}

"""
    IrregularTimeIndex

A type alias for a tuple of dimensions containing a [`TimeIndex`](@ref) and any number of other dimensions.
"""
const IrregularTimeIndex = Tuple{
    A,
    Vararg{Dimension},
} where {A <: TimeDim{<:IrregularIndex}}

"""
    IrregularTimeseries

A type alias for a time series sampled at any times, evenly spaced or not. Every
[`RegularTimeseries`](@ref) is also an `IrregularTimeseries`. `x isa RegularTimeseries` is `true`
only if the times are a range; [`regularize`](@ref `TimeseriesBase.Utils.regularize`) converts evenly
spaced times to one (long or `Float32` times may need a larger `atol`).
"""
const IrregularTimeseries = AbstractToolsArray{
    T, N, <:IrregularTimeIndex,
    B,
} where {T, N, B}

"""
    BinaryTimeseries

A type alias for a time series of bits.
"""
const BinaryTimeseries = AbstractToolsArray{T, N, <:TimeIndex, B} where {T <: Bool, N, B}
const SpikeTrain = BinaryTimeseries

"""
    SpikeTrain

A type alias for a spike-train time series, which contains spike times in the time dimension and `true` for all values corresponding to a spike. The spike times can be retrieved with [`spiketimes`](@ref `TimeseriesBase.Utils.spiketimes`)`(x)`; `times(x)` also returns the bins without spikes, if there are any.
"""
SpikeTrain

"""
    UnivariateSpikeTrain

A type alias for a [`SpikeTrain`](@ref) with a single (time) dimension.
"""
const UnivariateSpikeTrain = typeintersect(UnivariateTimeseries, SpikeTrain)

"""
    MultivariateSpikeTrain

A type alias for a [`SpikeTrain`](@ref) with a time dimension and one further dimension.
"""
const MultivariateSpikeTrain = typeintersect(MultivariateTimeseries, SpikeTrain)

"""
    Timeseries(x, t)

Constructs a univariate time series with time `t` and data `x`.

## Examples
```jldoctest
julia> using TimeseriesBase

julia> t = 1:100;

julia> x = rand(100);

julia> ts = Timeseries(x, t);

julia> ts isa UnivariateRegular
true
```
"""
function Timeseries(x, t, dims::Vararg{Dimension}; kwargs...)
    return ToolsArray(x, 𝑡(t), dims...; kwargs...)
end

"""
    Timeseries(x, t, v)

Constructs a multivariate time series with time t, variable v, and data x.

## Examples
```jldoctest
julia> using TimeseriesBase

julia> t = 1:100;

julia> v = [:a, :b, :c];

julia> x = rand(100, 3);

julia> mts = Timeseries(x, t, v);

julia> mts isa MultivariateRegular
true
```
"""
function Timeseries(x, t, v, dims::Vararg{Dimension}; kwargs...)
    return ToolsArray(x, (𝑡(t), Var(v), dims...); kwargs...)
end

function Timeseries(x, dims::Vararg{Dimension}; kwargs...)
    return ToolsArray(x, dims; kwargs...)
end

convertconst(a, _) = a

"""
    UnivariateRegular

A type alias for a [`UnivariateTimeseries`](@ref) that is also a [`RegularTimeseries`](@ref).
"""
const UnivariateRegular = typeintersect(UnivariateTimeseries, RegularTimeseries)

"""
    MultivariateRegular

A type alias for a [`MultivariateTimeseries`](@ref) that is also a [`RegularTimeseries`](@ref).
"""
const MultivariateRegular = typeintersect(MultivariateTimeseries, RegularTimeseries)

end
