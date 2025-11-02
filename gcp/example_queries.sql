SELECT engine_id, DATE(ts) AS day,
  AVG(temp) AS avg_temp, AVG(vibration) AS avg_vibration,
  AVG(pressure) AS avg_pressure, AVG(speed) AS avg_speed
FROM `project.dataset.telemetry`
GROUP BY engine_id, day
ORDER BY day DESC;
