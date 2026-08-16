import os

# Run Celery tasks synchronously so task tests do not need Redis when parallelized.
os.environ.setdefault('CELERY_TASK_ALWAYS_EAGER', 'True')
os.environ.setdefault('CELERY_TASK_EAGER_PROPAGATES', 'True')
