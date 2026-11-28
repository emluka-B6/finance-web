document.addEventListener("DOMContentLoaded", () => {
    // Colours come from theme.css (via theme.js), so a re-brand also restyles
    // the charts without touching this file.
    const theme = window.AppTheme;
    const primary = theme ? theme.color("--app-primary", "#1d4ed8") : "#1d4ed8";
    const primaryFill = theme
        ? theme.rgba("--app-primary", 0.55, "#1d4ed8")
        : "rgba(29, 78, 216, 0.55)";
    const gridColor = theme ? theme.color("--app-chart-grid", "#e8edf5") : "#e8edf5";
    const textColor = theme ? theme.color("--app-chart-text", "#5b6b82") : "#5b6b82";

    const ctx = document.getElementById("activityChart");
    new Chart(ctx, {
        type: "bar",
        data: {
            labels: hours,
            datasets: [{
                label: "Hourly Activity",
                data: counts,
                backgroundColor: primaryFill,
                borderColor: primary,
                borderWidth: 1,
                borderRadius: 6
            }]
        },
        options: {
            plugins: {
                legend: { display: false }
            },
            scales: {
                x: {
                    title: { display: true, text: "Hour", color: textColor },
                    grid: { display: false },
                    ticks: { color: textColor },
                    border: { color: gridColor }
                },
                y: {
                    title: { display: true, text: "Activity Count", color: textColor },
                    beginAtZero: true,
                    grid: { color: gridColor },
                    ticks: { color: textColor },
                    border: { color: gridColor }
                }
            }
        }
    });
});
