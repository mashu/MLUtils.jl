# What `buffer` and `pin_memory` cost and save, for a `DataLoader` feeding a GPU.
#
#   julia --project=perf/pin -t auto perf/pin/bench_pin.jl
#
# Three measurements:
#   1. loading only     — one epoch of `for x in loader end`: time, bytes and allocation count.
#   2. loading + copy    — the same, plus a host→device copy of every batch.
#   3. micro-benchmarks  — the page-locking call itself, and a device copy out of pinned vs
#                          pageable memory, which is what pinning is meant to buy.
#
# Without a functional GPU the transfer sections are skipped and the `pin` rows measure only the
# cost of the structure walk.

using MLUtils
using BenchmarkTools
using CUDA
using Printf

const HAS_GPU = CUDA.functional()
if HAS_GPU
    MLUtils.pin!(x::Array) = CUDA.pin(x)
else
    @warn "No functional GPU: transfer benchmarks are skipped and pinning is a no-op."
end

const FEATURES = 4096
const N        = 8192
const BATCH    = 128
const BYTES    = FEATURES * BATCH * sizeof(Float32)      # per batch
const NBATCH   = N ÷ BATCH

const DATA = rand(Float32, FEATURES, N)

const CONFIGS = [("buffer=false  pin=false", (buffer = false, pin_memory = false)),
                 ("buffer=true   pin=false", (buffer = true,  pin_memory = false)),
                 ("buffer=false  pin=true ", (buffer = false, pin_memory = true)),
                 ("buffer=true   pin=true ", (buffer = true,  pin_memory = true)),
                 ("parallel=4    pin=true ", (buffer = false, pin_memory = true, parallel = 4)),
                 ("parallel=4 buf pin=true", (buffer = true,  pin_memory = true, parallel = 4))]

makeloader(kws) = DataLoader(DATA; batchsize = BATCH, partial = false, kws...)

drain(dl) = (acc = 0f0; for x in dl; acc += @inbounds x[1]; end; acc)

function drain_to_gpu!(dst, dl)
    CUDA.@sync for x in dl
        copyto!(dst, x)
    end
end

mib(bytes) = bytes / 2^20
gibs(bytes, seconds) = bytes / seconds / 2^30

@printf("\n%d batches/epoch of %d×%d Float32 (%.1f MiB each, %.0f MiB/epoch)\n\n",
        NBATCH, FEATURES, BATCH, mib(BYTES), mib(BYTES * NBATCH))

println("### loading only (no device copy)")
println(rpad("config", 26), rpad("time/epoch", 14), rpad("allocated", 14), "allocs")
for (label, kws) in CONFIGS
    dl = makeloader(kws)
    drain(dl)                                            # compile, and pin on the first pass
    trial = @benchmark drain($dl) samples = 5 evals = 1 seconds = 60
    @printf("%-26s%-14s%-14s%d\n", label,
            @sprintf("%.2f ms", minimum(trial).time / 1e6),
            @sprintf("%.1f MiB", mib(memory(trial))), allocs(trial))
end

if HAS_GPU
    dst = CUDA.zeros(Float32, FEATURES, BATCH)
    times = Float64[]
    for (_, kws) in CONFIGS
        dl = makeloader(kws)
        drain_to_gpu!(dst, dl)
        trial = @benchmark drain_to_gpu!($dst, $dl) samples = 5 evals = 1 seconds = 60
        push!(times, minimum(trial).time / 1e9)
    end

    println("\n### loading + host→device copy of every batch")
    println(rpad("config", 26), rpad("time/epoch", 14), rpad("throughput", 14), "vs. baseline")
    for (i, (label, _)) in enumerate(CONFIGS)
        @printf("%-26s%-14s%-14s%.2f×\n", label,
                @sprintf("%.2f ms", 1000 * times[i]),
                @sprintf("%.2f GiB/s", gibs(BYTES * NBATCH, times[i])),
                times[1] / times[i])
    end

    println("\n### micro-benchmarks (one batch)")
    pageable = Array{Float32}(undef, FEATURES, BATCH)
    pinned = Array{Float32}(undef, FEATURES, BATCH)
    CUDA.pin(pinned)

    print(rpad("CUDA.pin, fresh array", 32))
    @btime CUDA.pin(x) setup = (x = Array{Float32}(undef, FEATURES, BATCH)) evals = 1
    print(rpad("CUDA.pin, already pinned", 32))
    @btime CUDA.pin($pinned)
    print(rpad("copy to device, pageable", 32))
    @btime CUDA.@sync copyto!($dst, $pageable)
    print(rpad("copy to device, pinned", 32))
    @btime CUDA.@sync copyto!($dst, $pinned)
end
