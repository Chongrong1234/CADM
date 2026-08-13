from pipeline import main


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--exp_config", type=str, default="config/experiments/default.yaml")
    parser.add_argument("--method", type=str, default=None)
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--override", action="append", default=[])
    parser.add_argument("--synthetic-dataset", action="store_true")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()
    args.override.append("clip_min=-3.0")
    args.override.append("clip_max=3.0")
    main(args)
