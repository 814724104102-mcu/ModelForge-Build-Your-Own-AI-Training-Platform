FROM node:24-slim
WORKDIR /web
COPY frontend/package*.json ./
RUN --mount=type=secret,id=ca,target=/etc/ssl/certs/ca-certificates.crt NODE_EXTRA_CA_CERTS=/etc/ssl/certs/ca-certificates.crt npm ci --no-audit --no-fund
COPY frontend .
ENV API_ORIGIN=http://api:8000 NEXT_TELEMETRY_DISABLED=1
RUN npm run build && chown -R node .next && chmod a+r package.json next.config.mjs
USER node
CMD ["npm","run","start"]
