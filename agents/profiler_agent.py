from tools.profiling_tools import (
    load_dataset,
    profile_dataset
)


def profiler_agent(file_path, rules=None):

    print("[Profiler Agent] Started")

    df = load_dataset(file_path)

    if df.empty:
        raise ValueError("Dataset is empty")

    report = profile_dataset(df, rules)

    print("[Profiler Agent] Analysis completed")

    return report