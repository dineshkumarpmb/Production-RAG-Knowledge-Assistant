# The web app: built with Node, served by an unprivileged nginx that also proxies /api/ to the
# API, so the browser talks to one origin (no CORS) and answers stream through unbuffered.

# --- build ------------------------------------------------------------------------------------
FROM node:22.20.0-alpine3.22 AS build
WORKDIR /src
COPY package.json package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY . .
RUN npm run build

# --- serve ------------------------------------------------------------------------------------
FROM nginxinc/nginx-unprivileged:1.29.1-alpine AS runtime
COPY nginx.conf /etc/nginx/conf.d/default.conf
COPY --from=build /src/dist /usr/share/nginx/html
EXPOSE 8080
# Runs as the image's non-root `nginx` user (uid 101) on port 8080.
