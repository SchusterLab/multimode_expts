"""`uv run mm-monitor [-n N] [-u USER]`: queue and recent job history, updated every 5 s."""
import argparse
import sys
import time

from job_server import JobClient


def main():
    parser = argparse.ArgumentParser(description="Monitor the job queue")
    parser.add_argument("-n", "--lines", type=int, default=10, help="number of history entries to show (default: 10)")
    parser.add_argument("-u", "--user", type=str, default=None, help="filter history by user")
    args = parser.parse_args()

    limit = args.lines
    user = args.user

    client = JobClient()

    # Check server health
    health = client.health_check()
    print(f"Server status:    {health['status']}")
    print(f"Pending jobs:     {health['pending_jobs']}")
    print(f"Running jobs:     {health['running_jobs']}")

    # View current queue (pending and running jobs)
    client.print_queue()


    # Monitor recent job history

    prev_output = ''
    prev_lines = 0

    while True:
        history = client.get_history(limit=limit, user=user)

        output = ''

        for job in history:
            job_id = job['job_id']
            result = client.get_status(job_id)
            created = result.created_at.strftime('%Y-%m-%d %H:%M:%S') if result.created_at else 'N/A'
            completed = result.completed_at.strftime('%H:%M:%S') if result.completed_at else '...'
            expt_class = result.experiment_class or 'N/A'
            output += f"{job['user']}\t{job['status']:10s}  {created} -> {completed}  {expt_class}\n"
            if result.data_file_path:
                output += f"\t  {result.data_file_path}\n"

        if output != prev_output:
            # Move cursor up to overwrite previous output
            if prev_lines > 0:
                sys.stdout.write(f"\033[{prev_lines}A\033[J")

            header = f"Recent Job History (last change in status: {time.strftime('%Y-%m-%d %H:%M:%S')})\n"
            header += "-" * 80 + "\n"
            full_output = header + output
            sys.stdout.write(full_output)
            sys.stdout.flush()

            prev_lines = full_output.count('\n')
            prev_output = output
        time.sleep(5)


if __name__ == "__main__":
    main()
