-- Run this with a Postgres superuser (e.g. `psql -U postgres -f scripts/init_postgres.sql`)
-- Creates the application database. Tables themselves are created
-- automatically by the app on startup (app/db/session.py: init_db()).

CREATE DATABASE tcs_forecast_agent;

-- Optional: create a dedicated application role instead of using the
-- default postgres superuser.
-- CREATE USER tcs_app_user WITH PASSWORD 'change-me';
-- GRANT ALL PRIVILEGES ON DATABASE tcs_forecast_agent TO tcs_app_user;
