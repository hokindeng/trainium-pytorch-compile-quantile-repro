"""torch.quantile under torch.compile(backend="neuron") returns wrong values (no error)."""
import torch
import torch_neuronx  # noqa: F401

def versions():
    import importlib.metadata as md
    import platform

    found = []
    for n in ("torch", "torch-neuronx", "neuronx-cc"):
        try:
            found.append(f"{n} {md.version(n)}")
        except md.PackageNotFoundError:
            pass
    return ", ".join(found) + f", Python {platform.python_version()}"

print(versions())
x = torch.randn(4, 16, generator=torch.Generator().manual_seed(0))
bad = 0
for q in (0.0, 0.25, 0.3, 0.5, 0.75, 1.0):

    def f(t, q=q):
        return torch.quantile(t, q, dim=-1)

    cpu = f(x)
    eager = f(x.to("neuron")).cpu()
    compiled = torch.compile(f, backend="neuron", dynamic=False)(x.to("neuron")).cpu()
    ok = torch.allclose(cpu, compiled, atol=1e-5)
    bad += not ok
    print(f"q={q}")
    print("  cpu      ", [round(v, 4) for v in cpu.tolist()])
    print("  eager    ", [round(v, 4) for v in eager.tolist()], "ok" if torch.allclose(cpu, eager, atol=1e-5) else "WRONG")
    print("  compiled ", [round(v, 4) for v in compiled.tolist()], "ok" if ok else "WRONG")

# what the compiled graph seems to compute instead
s = torch.sort(x, dim=-1).values
print("sorted row 0:", [round(v, 4) for v in s[0].tolist()])
print("RESULT:", f"BUG REPRODUCED ({bad} of 6 quantiles wrong when compiled)" if bad else "all quantiles match")
