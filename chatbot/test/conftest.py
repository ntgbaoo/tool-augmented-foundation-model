import os
from pathlib import Path

# Coverage and testmon read these when they start, which is after this file is imported.
_BUILD_DIR = Path(__file__).resolve().parents[1] / '.build'
_BUILD_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault('COVERAGE_FILE', str(_BUILD_DIR / '.coverage'))
os.environ.setdefault('TESTMON_DATAFILE', str(_BUILD_DIR / '.testmondata'))

# Run Celery tasks synchronously so task tests do not need Redis when parallelized.
os.environ.setdefault('CELERY_TASK_ALWAYS_EAGER', 'True')
os.environ.setdefault('CELERY_TASK_EAGER_PROPAGATES', 'True')
