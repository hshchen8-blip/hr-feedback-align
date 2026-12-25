const pages = [...document.querySelectorAll("[data-page]")];
const links = [...document.querySelectorAll(".masthead a")];

function route() {
  const wanted = location.hash.slice(1);
  const current = pages.some((page) => page.dataset.page === wanted) ? wanted : "about";
  for (const page of pages) page.hidden = page.dataset.page !== current;
  for (const link of links) {
    if (link.hash === `#${current}`) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  }
  scrollTo(0, 0);
}

addEventListener("hashchange", route);
route();

for (const list of document.querySelectorAll("[role=tablist]")) {
  const tabs = [...list.querySelectorAll("[role=tab]")];
  const open = (tab) => {
    for (const item of tabs) {
      const selected = item === tab;
      item.setAttribute("aria-selected", String(selected));
      item.tabIndex = selected ? 0 : -1;
      document.getElementById(item.getAttribute("aria-controls")).hidden = !selected;
    }
  };
  list.addEventListener("click", (event) => {
    const tab = event.target.closest("[role=tab]");
    if (tab) open(tab);
  });
  list.addEventListener("keydown", (event) => {
    const step = { ArrowRight: 1, ArrowLeft: -1 }[event.key];
    if (!step) return;
    const next = tabs[(tabs.indexOf(document.activeElement) + step + tabs.length) % tabs.length];
    open(next);
    next.focus();
  });
}

for (const select of document.querySelectorAll("[data-choices]")) {
  const show = () => {
    for (const item of document.getElementById(select.dataset.choices).children) {
      item.hidden = item.dataset.choice !== select.value;
    }
  };
  select.addEventListener("change", show);
  show(); // The browser may restore an earlier choice on reload.
}
