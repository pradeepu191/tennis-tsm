"""Create the subject-disjoint train/val/test split.

Splits are over SUBJECT IDs, so no player appears in more than one set.
Run once, commit data/splits/subjects.json, and do not regenerate without telling the team.
"""
import argparse
import json
import os
import random


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-subjects", type=int, default=55)
    parser.add_argument("--val", type=int, default=8)
    parser.add_argument("--test", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "splits", "subjects.json"))
    args = parser.parse_args()

    subjects = list(range(1, args.num_subjects + 1))
    random.Random(args.seed).shuffle(subjects)

    test = sorted(subjects[: args.test])
    val = sorted(subjects[args.test : args.test + args.val])
    train = sorted(subjects[args.test + args.val :])

    assert not (set(train) & set(val)) and not (set(train) & set(test)) and not (set(val) & set(test))

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({"seed": args.seed, "train": train, "val": val, "test": test}, f, indent=2)
    print(f"train {len(train)} / val {len(val)} / test {len(test)} subjects -> {args.out}")


if __name__ == "__main__":
    main()
