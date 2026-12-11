import subprocess
import sys
import time
import uuid
import psutil

GIB = 1024**3
marker = "hpc_monitor=" + uuid.uuid4().hex

command = [
    "mpiexec", "-n", "4",
    sys.executable, "-u", "-X", marker,
    "-m", "mpi4py", "main.py", "mpi",
    *sys.argv[1:]
]

initial = psutil.virtual_memory()
peak_system = initial.total - initial.available
peak_mpi = 0
observed = False

job = subprocess.Popen(command)

while job.poll() is None:
    rss = 0
    for p in psutil.process_iter(["cmdline"]):
        try:
            if marker in (p.info["cmdline"] or []):
                rss += p.memory_info().rss
                observed = True
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue

    peak_mpi = max(peak_mpi, rss)

    memory = psutil.virtual_memory()
    peak_system = max(
        peak_system,
        memory.total - memory.available
    )

    time.sleep(0.25)

print("\n--- RAM statistics ---")
print(f"Total RAM: {initial.total / GIB:.3f} GiB")
print(f"RAM before: {(initial.total-initial.available)/GIB:.3f} GiB")
if observed:
    print(f"MPI peak RAM: {peak_mpi / GIB:.3f} GiB")
else:
    print("MPI peak RAM: unavailable")
print(f"System peak RAM: {peak_system / GIB:.3f} GiB")
print(f"Maximum RAM load: {100 * peak_system / initial.total:.1f}%")

raise SystemExit(job.returncode)
