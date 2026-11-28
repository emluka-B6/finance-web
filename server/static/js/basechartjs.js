// Base attempt for testing chart.js with zoom and pan functionality. 
// This is a work in progress and will be used as a base for future development. 
document.addEventListener("DOMContentLoaded", () => {
  let stockChart;

  const scales = {
    x: {
        position: 'bottom',
        type: 'timeseries',
        ticks: {
            autoSkip: true,
            autoSkipPadding: 50,
            maxRotation: 0,
            major: {
                enabled: true
            }
        },
        time: {
            displayFormats: {
                hour: 'HH:mm',
                minute: 'HH:mm',
                second: 'HH:mm:ss'
            }
        }
    },
    y: {
        position: 'right',
        ticks: {
            callback: (val, index, ticks) => index === 0 || index === ticks.length - 1 ? null : val,
        },
        grid: {
            borderColor: 'green',
            color: 'rgba( 0, 0, 0, 0.1)',
        },
        title: {
            display: true,
            text: (ctx) => ctx.scale.axis + ' axis',
        }
    },
  };

  function createTimeSeriesData({ count, min, max }) {
    return  Array.from({ length: count }, (_, i) => ({
        x: Date.now() + i * 60_000,
        y: +(Math.random() * (max - min) + min).toFixed(2)
    }));
  }

  const NUMBER_CFG = {count: 200, min: 0, max: 100};
    const data = {
    datasets: [{
        label: 'My First dataset',
        borderColor: 'blue',
        backgroundColor: 'lightblue',
        pointBorderColor: 'red',
        pointBackgroundColor: 'lightred',
        pointBorderWidth: 1,
        data: createTimeSeriesData(NUMBER_CFG),
    }]
  };
  const zoomOptions = {
    pan: {
        enabled: true,
        modifierKey: 'ctrl',
        mode: 'x',
    },
    zoom: {
        wheel: {
            enabled: true,
        },
        mode: 'x',
    },
  };

  const panStatus = () => zoomOptions.pan.enabled ? 'enabled' : 'disabled';
  const zoomStatus = () => zoomOptions.zoom.wheel.enabled ? 'enabled' : 'disabled';

  function createChart() {
    return new Chart(ctx, {
        type: 'scatter',
        data: data,
        options: {
            scales: scales,
            plugins: {
                zoom: zoomOptions,
                title: {
                    display: true,
                    position: 'bottom',
                    text: (ctx) => 'Zoom: ' + zoomStatus() + ', Pan: ' + panStatus()
                }
            }
        }
    });
  }

  // ===== Initialize chart =====
  const ctx = document.getElementById("stockChart").getContext("2d");
  stockChart = createChart();
  // Reset zoom button
  document.getElementById("btn-reset-zoom").addEventListener("click", () => {
    stockChart.resetZoom();
  });
});