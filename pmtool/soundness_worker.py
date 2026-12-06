import pickle
import sys


def main(argv):
    in_path, out_path = argv[1], argv[2]
    try:
        with open(in_path, "rb") as fh:
            net, im, fm = pickle.load(fh)
        import pm4py
        from pmtool.discovery import compact_diagnostics, parse_soundness_result
        status, diag = parse_soundness_result(pm4py.check_soundness(net, im, fm))
        out = ("ok", status, compact_diagnostics(diag))
    except BaseException as e:  # noqa: BLE001
        out = ("err", f"{type(e).__name__}: {e}")
    with open(out_path, "wb") as fh:
        pickle.dump(out, fh)


if __name__ == "__main__":
    main(sys.argv)
