# Fleetbase Dispatch Console (static, no build step)
FROM nginx:alpine
COPY index.html /usr/share/nginx/html/index.html
COPY assets /usr/share/nginx/html/assets
COPY fleetbase.config.json /usr/share/nginx/html/fleetbase.config.json
COPY nginx.conf /etc/nginx/conf.d/default.conf
EXPOSE 4200
CMD ["nginx", "-g", "daemon off;"]
