document.addEventListener("DOMContentLoaded", () => {
  const config = window.CHART_CONFIG;

  // ===== State =====
  let currentSymbol = config.symbol;
  let currentName = config.name;
  let rawOhlc = config.ohlcData;
  let chartInterval = "1d";
  let stockChart;
  let currIntervalButton;

  // Chart type is always "line" for this chart
  const chartType = "line";

  // ===== Favorites =====
  const favBtn = document.getElementById("fav-btn");
  const favIcon = document.getElementById("fav-icon");

  favBtn.addEventListener("click", () => {
    // Toggle icon state
    const isFav = favIcon.classList.contains("fas");

    // Temporary pop animation
    favIcon.classList.add("active");
    setTimeout(() => favIcon.classList.remove("active"), 200);

    // Toggle Font Awesome classes
    favIcon.classList.toggle("fas", !isFav);
    favIcon.classList.toggle("far", isFav);

    const url = `/toggle_favorite/${encodeURIComponent(currentSymbol)}?
                 name=${encodeURIComponent(currentName)}`;

    console.log(" url " + url);
    fetch(url, { method: "POST" })
      .then(resp => resp.json())
      .then(data => console.log("Favorite updated:", data))
      .catch(err => console.error("Error updating favorite:", err));
  });

  // ===== Chart helpers =====
  const isAxisShortLabel = (interval) => {
    return interval === "1d" || interval === "1wk" || interval === "4h";
  };

  const isTooltipShortLabel = (interval) => {
    return interval === "1d" || interval === "1wk";
  };

  function createTimeScale(interval) {
    return {
      type: "timeseries",
    //   time: {
    //     unit: isTooltipShortLabel(interval) ? "day" : "hour",
    //   },
      ticks: {
        autoSkip: true,
        maxRotation: 0,
        autoSkipPadding: 100,
        // callback: function (value) {
        //   const date = new Date(value);
        //   const pad = (n) => String(n).padStart(2, "0");
        //   if (isAxisShortLabel(interval)) {
        //     return `${pad(date.getDate())}/${pad(date.getMonth() + 1)}/${date.getFullYear()}`;
        //   } else {
        //     return `${pad(date.getDate())}/${pad(date.getMonth() + 1)}/${date.getFullYear()} ${pad(date.getHours())}:${pad(date.getMinutes())}`;
        //   }
        // },
      },
    };
  }

  function createTooltip(context) {
    const date = new Date(context[0].parsed.x);

    if (isTooltipShortLabel(chartInterval)) {
      return date.toLocaleDateString("en-GB", {
        day: "2-digit",
        month: "2-digit",
        year: "numeric",
      });
    } else {
      return date
        .toLocaleString("en-GB", {
          day: "2-digit",
          month: "2-digit",
          year: "numeric",
          hour: "2-digit",
          minute: "2-digit",
          hour12: false,
        })
        .replace(",", "");
    }
  }

  function createDataset() {
    return {
      data: rawOhlc.map((d) => ({ x: Date.parse(d.x), y: d.c })),
      borderColor: "blue",
      backgroundColor: "lightblue",
      fill: false,
      tension: 0.3,
    };
  }

  function createChart() {
    return new Chart(ctx, {
      type: "scatter",
      data: {
        datasets: [createDataset()],
      },
      options: {
        // responsive: true,
        // maintainAspectRatio: false,
        plugins: {
        //   tooltip: {
        //     mode: "index",
        //     intersect: false,
        //     callbacks: { title: createTooltip },
        //   },
        //   legend: { display: false },
          zoom: {
            pan: {
              enabled: true,
            //   modifierKey: 'ctrl',
              mode: "x",
            },
            zoom: {
              wheel: {
                enabled: true,
              },
              mode: "x",
            },
          },
        },
        scales: { 
          x: createTimeScale(chartInterval),
        //   y: {
        //     beginAtZero: false,
        //   }
        },
      },
    });
  }

  function loadData(interval, intervalButton, oldIntervalButton) {
    fetch(`/get_ohlc?symbol=${currentSymbol}&interval=${interval}`)
      .then((response) => response.json())
      .then((data) => {
        rawOhlc = data.ohlc;
        chartInterval = interval;

        stockChart.data.datasets[0].data = rawOhlc.map((d) => ({ x: Date.parse(d.x), y: d.c }));

        stockChart.options.scales.x = createTimeScale(chartInterval);
        stockChart.update();
        stockChart.resetZoom();

        intervalButton.classList.remove("btn-outline-primary");
        intervalButton.classList.add("btn-primary");
        oldIntervalButton.classList.remove("btn-primary");
        oldIntervalButton.classList.add("btn-outline-primary");
      });
  }

  // ===== Initialize chart =====
  const ctx = document.getElementById("stockChart").getContext("2d");
  currIntervalButton = document.getElementById("btn-1d");
  stockChart = createChart();

  // ===== Event listeners =====
  // Interval buttons
  document.querySelectorAll(".interval-button").forEach((button) => {
    button.addEventListener("click", () => {
      loadData(button.dataset.interval, button, currIntervalButton);
      currIntervalButton = button;
    });
  });

  // Chart type buttons - do nothing for linear chart
  document.getElementById("btn-line").addEventListener("click", () => {});
  document.getElementById("btn-candlestick").addEventListener("click", () => {});
  document.getElementById("btn-ohlc").addEventListener("click", () => {});

  // Reset zoom button
  document.getElementById("btn-reset-zoom").addEventListener("click", () => {
    stockChart.resetZoom();
  });
});