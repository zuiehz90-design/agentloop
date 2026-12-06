FROM python:3.12-slim

# The container is run with --read-only; keep the interpreter from trying to
# write caches into site-packages and give it a writable HOME via the tmpfs.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOME=/tmp \
    LANG=C.UTF-8

RUN useradd --no-create-home --uid 10001 --shell /usr/sbin/nologin sandbox

WORKDIR /workspace
USER 10001

CMD ["python", "-c", "print('agentloop sandbox ready')"]
