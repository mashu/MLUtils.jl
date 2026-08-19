# Pinned (page-locked) host memory: `DataLoader(...; pin_memory)`, the analog of PyTorch's
# `DataLoader(pin_memory=True)`. A GPU can DMA only out of memory the OS will not move or swap.

"""
    MLUtils.pin!(x)

Page-lock the host array `x` in place. Only a no-op fallback is defined here, page-locking
being a backend call; add a method to give `DataLoader(...; pin_memory=true)` something to do:

    MLUtils.pin!(x::Array) = CUDA.pin(x)

It is called once per array per batch, so it must tolerate memory it has already pinned,
and should return quickly in that case.
"""
pin!(x) = x

"""
    MLUtils.pin_memory!(pin, batch)

Apply `pin` to every dense host array in `batch`, descending into tuples, named tuples, dicts
and vectors of observations. Numeric arrays that are not dense host arrays — device arrays,
views, `BitArray`s — are left alone. Pinning is in place, so `batch` itself is unchanged.
"""
pin_memory!(pin, x) = nothing
pin_memory!(pin, x::AbstractArray{<:Number}) = nothing
pin_memory!(pin, x::Array{<:Number}) = (pin(x); nothing)
pin_memory!(pin, x::AbstractArray) = foreach(el -> pin_memory!(pin, el), x)
pin_memory!(pin, x::Union{Tuple,NamedTuple}) = foreach(el -> pin_memory!(pin, el), x)
pin_memory!(pin, x::AbstractDict) = foreach(v -> pin_memory!(pin, v), values(x))

pinbatch(::Nothing, batch) = batch
pinbatch(pin, batch) = (pin_memory!(pin, batch); batch)

pinfunction(pin_memory::Bool) = pin_memory ? pin! : nothing
pinfunction(pin_memory) = pin_memory
