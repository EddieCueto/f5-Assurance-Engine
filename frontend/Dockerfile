# syntax=docker/dockerfile:1
# Part C: React + Vite analyst front end. Stage 1 type-checks, runs the component tests and builds;
# stage 2 is the stdlib Python server (serves dist/ and /explorer/, proxies /api/* to the engine). Multi-arch.
FROM node:22.12.0-bookworm-slim AS build
WORKDIR /ui
COPY package.json package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY tsconfig.json vite.config.ts index.html ./
COPY src src
RUN npm test && npm run build

FROM python:3.11.11-slim-bookworm
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
RUN useradd -u 1000 -m app
WORKDIR /srv/ui
COPY server.py ./
COPY explorer explorer
COPY --from=build /ui/dist dist
USER app
EXPOSE 8080
CMD ["python", "server.py"]
