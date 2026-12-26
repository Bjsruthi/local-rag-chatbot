"""Linux container entry point. Hold the database directory lock across exec."""

import os
import sys


def main():
    import fcntl

    fd = os.open(os.environ["DB_FOLDER"], os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        sys.exit("Database busy. Stop the app or wait for ingestion to finish.")
    os.set_inheritable(fd, True)
    os.execvp(sys.argv[1], sys.argv[1:])


if __name__ == "__main__":
    main()
