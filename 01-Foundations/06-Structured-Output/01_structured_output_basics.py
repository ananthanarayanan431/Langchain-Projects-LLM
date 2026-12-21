"""Step 1: get a typed Python object back instead of free text.

`model.with_structured_output(Schema)` sends your Pydantic schema to the model
(as a tool or a native JSON-schema mode, depending on the provider) and parses
the reply into an instance of Schema. No regex, no json.loads, no "please reply in JSON".

Run:  uv run 01_structured_output_basics.py
"""

import json
from pathlib import Path

from llm_config import get_chat_model
from schemas import JobPost, JobPosts

DATA = Path(__file__).parent / "data"


def extract_job(model, text: str) -> JobPost:
    """Extract a single job post."""
    return model.with_structured_output(JobPost).invoke(
        f"Extract the job post from this text:\n\n{text}"
    )


def extract_all_jobs(model, text: str) -> list[JobPost]:
    """Extract every job post. Wrap the list in a model: the top level must be an object."""
    result = model.with_structured_output(JobPosts).invoke(
        f"Extract every job post from this text. Posts are separated by '---'.\n\n{text}"
    )
    return result.posts


def main() -> None:
    model = get_chat_model()
    text = (DATA / "job_posts.txt").read_text()

    print("Schema the model receives:")
    print(json.dumps(JobPost.model_json_schema(), indent=2)[:800], "...\n")

    first = extract_job(model, text.split("---")[0])
    print("One post ->", first.model_dump_json(indent=2))

    for job in extract_all_jobs(model, text):
        pay = f"{job.salary.min_amount:,}-{job.salary.max_amount:,} {job.salary.currency}" if job.salary else "n/a"
        print(f"- {job.company}: {job.title} [{job.seniority}, {job.work_mode.value}] pay={pay}")


if __name__ == "__main__":
    main()
