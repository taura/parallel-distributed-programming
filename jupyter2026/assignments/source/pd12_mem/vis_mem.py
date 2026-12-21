"""vis_mem.py : plot results of mem

each run of mem prints the command line, the pages, and the result:

    === ./mem -t cpu -m ddr -n 4096 -a 1m ===
    ...
    --- result ---
    bytes : 4096
    ns_per_step : 1.234
    ...

usage (in a notebook):
    import vis_mem
    vis_mem.plot("bytes", "ns_per_step", "lat.txt")
    vis_mem.plot("bytes", "cycles_per_step", "lat.txt", only="-t cpu")

runs whose command lines are the same except for the option that gives x
(e.g., -n for bytes) make one line of the graph
"""
import matplotlib.pyplot as plt

# the options that change each x
VARY = {
    "bytes": ["-n"],
    "C": ["-c"],
    "threads": ["--threads"],
    "teams": ["--teams"],
    "chains": ["-c", "--threads", "--teams"],
    "L": ["-l"],
}


def parse(filename):
    """return the list of runs (dicts) in filename;
    run["cmd"] is the command line and the other keys are the results"""
    runs = []
    cur = None
    in_result = False
    with open(filename) as fp:
        for line in fp:
            line = line.strip()
            if line.startswith("=== ") and line.endswith(" ==="):
                cur = {"cmd": line[4:-4]}
                runs.append(cur)
                in_result = False
            elif line.startswith("---"):
                in_result = (line == "--- result ---")
            elif cur is not None and in_result and " : " in line:
                k, v = line.split(" : ", 1)
                try:
                    v = float(v)
                except ValueError:
                    pass
                cur[k] = v
    return [r for r in runs if "ns_per_step" in r]


def series_label(cmd, vary):
    """cmd with the values of the options in vary replaced by X"""
    words = cmd.split()
    for i in range(1, len(words)):
        if words[i - 1] in vary:
            words[i] = "X"
    return " ".join(words)


def plot(x, y, filenames, only=None, logx=True, logy=True, xmin=None, xmax=None, title=None):
    """plot y against x for the runs in filenames (a file name or a list of them);
    only : a string or a list of strings; plot only runs whose command lines contain all of them
    xmin, xmax : plot only runs whose x is in [xmin, xmax]"""
    if isinstance(filenames, str):
        filenames = [filenames]
    if isinstance(only, str):
        only = [only]
    vary = VARY.get(x, [])
    series = {}
    for filename in filenames:
        for r in parse(filename):
            if only and not all(s in r["cmd"] for s in only):
                continue
            if xmin is not None and r[x] < xmin:
                continue
            if xmax is not None and r[x] > xmax:
                continue
            series.setdefault(series_label(r["cmd"], vary), []).append(r)
    plt.figure(figsize=(9, 5.5))
    for label, runs in series.items():
        runs.sort(key=lambda r: r[x])
        plt.plot([r[x] for r in runs], [r[y] for r in runs], marker="o", label=label)
    if logx:
        plt.xscale("log", base=2)
    if logy:
        plt.yscale("log")
    plt.xlabel(x)
    plt.ylabel(y)
    if title:
        plt.title(title)
    plt.grid(True, which="both", alpha=0.3)
    plt.legend(fontsize="small")
    plt.show()
