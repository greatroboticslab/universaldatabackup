"""Upload API for other apps.  Needs BACKUP_API_KEY (environment variable, or a line in secrets.env).

    python server.py                      # http://127.0.0.1:8000  (this computer only)
    python server.py --host 0.0.0.0       # reachable from other machines: put HTTPS in front of it first
    python server.py --port 9000 --config other.yaml
Interactive docs once running: http://127.0.0.1:8000/docs
"""
from backup.server import main

if __name__ == "__main__":
    main()
