let searchTimer = null;
let isFetching = false;
let pendingQuery = null;
let lastResults = [];
const tickersOutput = document.getElementById("search-results");
const tickersInput = document.getElementById("ticker-search");

function showTickers(resultArray) {
  tickersOutput.innerHTML = "";

  resultArray.slice(0, 8).forEach(item => {
    const li = document.createElement("li");
    li.className = "search-list-item";

    // A real <button> keeps the result keyboard- and screen-reader-friendly.
    const button = document.createElement("button");
    button.type = "button";
    button.className = "app-search-option";

    const symbol = document.createElement("strong");
    symbol.textContent = item.symbol;
    button.appendChild(symbol);
    button.appendChild(document.createTextNode(` — ${item.name}`));

    button.addEventListener("click", () => {
      window.location.href = `/chart/${encodeURIComponent(item.symbol)}`;
    });

    li.appendChild(button);
    tickersOutput.appendChild(li);
  });

  tickersOutput.classList.toggle("show", resultArray.length > 0);
}

function fetchPendingTickers(query) {
    // process any query that arrived while fetching
    if (pendingQuery && pendingQuery !== query) {
      const nextQuery = pendingQuery;
      pendingQuery = null;
      fetchTickers(nextQuery);
    }
}

function showLastTickers(query) {
  if (lastResults.length > 0) {
    const filtered = lastResults.filter(item =>
      item.name.toLowerCase().includes(query.toLowerCase()) ||
      item.symbol.toLowerCase().includes(query.toLowerCase())
    );

    if (filtered.length > 0) {
      showTickers(filtered);
      return true;
    }
  }
  return false;
}

function shoulPostpone(query) {
  // if a fetch is running, remember we have a pending query
  if (isFetching) {
    pendingQuery = query;
    return true;
  }
  return false;
}

async function fetchTickers(query) {
  if (shoulPostpone(query))
    return
  try {
    isFetching = true;
    const response = await fetch(`/search_ttl_cache_ticker?q=${encodeURIComponent(query)}`);
    if (!response.ok)
      throw new Error("Fetch error " + response.status);

    lastResults = await response.json();

    if (pendingQuery)
      showLastTickers(pendingQuery);
    else
      showTickers(lastResults);

  } catch (err) {
    console.error("Ticker search failed:", err);
  } finally {
    isFetching = false;
    fetchPendingTickers();
  }
}

// Debounce the input
tickersInput.addEventListener("input", (e) => {
  const query = e.target.value.trim();
  if (!query || query.length < 3)
    return showTickers([]);

  showLastTickers(query);

  clearTimeout(searchTimer);                                        //cancel 400ms timer
  const FETCH_DELAY = 400;
  searchTimer = setTimeout(() => fetchTickers(query), FETCH_DELAY); //after 400ms call fetchTickers
});

// Keyboard navigation: ArrowDown from the input moves into the result list,
// ArrowUp/Down move between results and Escape closes the list.
tickersInput.addEventListener("keydown", (event) => {
  if (event.key === "ArrowDown") {
    const firstOption = tickersOutput.querySelector(".app-search-option");
    if (firstOption) {
      event.preventDefault();
      firstOption.focus();
    }
  } else if (event.key === "Escape") {
    showTickers([]);
  }
});

tickersOutput.addEventListener("keydown", (event) => {
  const options = Array.from(tickersOutput.querySelectorAll(".app-search-option"));
  const index = options.indexOf(document.activeElement);

  if (event.key === "ArrowDown") {
    event.preventDefault();
    const next = options[Math.min(index + 1, options.length - 1)];
    if (next) next.focus();
  } else if (event.key === "ArrowUp") {
    event.preventDefault();
    if (index <= 0) {
      tickersInput.focus();
    } else {
      options[index - 1].focus();
    }
  } else if (event.key === "Escape") {
    showTickers([]);
    tickersInput.focus();
  }
});

// Hide on click outside
document.addEventListener("click", (event) => {
  if (!tickersOutput.contains(event.target) && event.target !== tickersInput) {
    showTickers([]);
  }
});
