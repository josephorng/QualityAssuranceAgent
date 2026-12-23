"""Inline JavaScript for page tabs, delete/rebuild buttons, playback, and the index."""

from __future__ import annotations




_PAGE_TABS_SCRIPT = """
(function () {
  var buttons = Array.prototype.slice.call(document.querySelectorAll(".tabs button[data-tab]"));
  var panels = Array.prototype.slice.call(document.querySelectorAll(".tab-panel[data-tab]"));
  if (!buttons.length || !panels.length) return;
  var allowed = {};
  buttons.forEach(function (btn) {
    var id = btn.getAttribute("data-tab");
    if (id) allowed[id] = true;
  });

  function activate(tabId) {
    var resolved = allowed[tabId] ? tabId : "steps";
    buttons.forEach(function (btn) {
      var active = btn.getAttribute("data-tab") === resolved;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-selected", active ? "true" : "false");
    });
    panels.forEach(function (panel) {
      var active = panel.getAttribute("data-tab") === resolved;
      if (active) panel.removeAttribute("hidden");
      else panel.setAttribute("hidden", "");
    });
    if (window.location.hash !== "#" + resolved) {
      try { history.replaceState(null, "", "#" + resolved); } catch (e) {}
    }
  }

  buttons.forEach(function (btn) {
    btn.addEventListener("click", function () {
      activate(btn.getAttribute("data-tab") || "steps");
    });
  });

  window.addEventListener("hashchange", function () {
    activate((window.location.hash || "#steps").replace(/^#/, ""));
  });
  activate((window.location.hash || "#steps").replace(/^#/, ""));
})();
""".strip()

_DELETE_PAGE_SCRIPT = """
(function () {
  var btn = document.querySelector("button.delete-page");
  if (!btn) return;
  btn.addEventListener("click", function () {
    if (window.location.protocol === "file:") {
      window.alert("無法刪除：請從主程式的「報告列表」開啟此頁（需本機服務）。");
      return;
    }
    var runId = btn.getAttribute("data-run-id") || "";
    if (!runId) {
      window.alert("缺少資料夾資訊。");
      return;
    }
    var kind = btn.getAttribute("data-kind-label") || "報告";
    var label = btn.getAttribute("data-run-label") || runId;
    if (!window.confirm("確定刪除" + kind + "「" + label + "」？\\n將刪除整個資料夾，且無法復原。")) {
      return;
    }
    btn.disabled = true;
    fetch("/api/runs/" + encodeURIComponent(runId) + "/delete", { method: "POST" })
      .then(function (response) {
        return response.json().then(function (payload) {
          return { ok: response.ok && payload && payload.ok, payload: payload || {} };
        }).catch(function () {
          return { ok: false, payload: {} };
        });
      })
      .then(function (result) {
        if (!result.ok) {
          btn.disabled = false;
          window.alert((result.payload && result.payload.error) || "刪除失敗");
          return;
        }
        var href = btn.getAttribute("data-index-href") || "../index.html";
        window.location.href = href;
      })
      .catch(function () {
        btn.disabled = false;
        window.alert("無法連線主程式，請確認主程式正在執行。");
      });
  });
})();
""".strip()

_REBUILD_PAGE_SCRIPT = """
(function () {
  var btn = document.querySelector("button.rebuild-page");
  if (!btn) return;
  btn.addEventListener("click", function () {
    if (window.location.protocol === "file:") {
      window.alert("無法重新產生報告：請從主程式的「報告列表」開啟此頁（需本機服務）。");
      return;
    }
    var runId = btn.getAttribute("data-run-id") || "";
    if (!runId) {
      window.alert("缺少資料夾資訊。");
      return;
    }
    btn.disabled = true;
    var deleteBtn = document.querySelector("button.delete-page");
    if (deleteBtn) deleteBtn.disabled = true;
    fetch("/api/runs/" + encodeURIComponent(runId) + "/rebuild", { method: "POST" })
      .then(function (response) {
        return response.json().then(function (payload) {
          return { ok: response.ok && payload && payload.ok, payload: payload || {} };
        }).catch(function () {
          return { ok: false, payload: {} };
        });
      })
      .then(function (result) {
        if (!result.ok) {
          btn.disabled = false;
          if (deleteBtn) deleteBtn.disabled = false;
          window.alert((result.payload && result.payload.error) || "重新產生報告失敗");
          return;
        }
        window.location.reload();
      })
      .catch(function () {
        btn.disabled = false;
        if (deleteBtn) deleteBtn.disabled = false;
        window.alert("無法連線主程式，請確認主程式正在執行。");
      });
  });
})();
""".strip()


_RECORDING_PLAYBACK_SCRIPT = """
(function () {
  var panel = document.getElementById("tab-playback");
  var dataEl = document.getElementById("recording-playback-frames");
  var img = document.getElementById("playback-image");
  var caption = document.getElementById("playback-caption");
  var prevBtn = document.getElementById("playback-prev");
  var toggleBtn = document.getElementById("playback-toggle");
  var nextBtn = document.getElementById("playback-next");
  var gotoBtn = document.getElementById("playback-goto");
  if (!panel || !dataEl || !img || !caption || !prevBtn || !toggleBtn || !nextBtn || !gotoBtn) return;

  var frames = [];
  try { frames = JSON.parse(dataEl.textContent || "[]"); } catch (e) { frames = []; }
  if (!frames.length) return;

  var index = 0;
  var timer = null;
  var INTERVAL_MS = 800;

  function captionText(frame) {
    if (frame.step) return frame.step + ". " + (frame.label || "");
    return frame.label || "";
  }

  function show(nextIndex) {
    index = (nextIndex + frames.length) % frames.length;
    var frame = frames[index];
    img.src = frame.src || "";
    img.alt = captionText(frame);
    caption.textContent = captionText(frame);
    gotoBtn.disabled = !frame.anchor;
  }

  function setToggleLabel() {
    var playing = timer !== null;
    toggleBtn.textContent = playing ? "暫停" : "播放";
    toggleBtn.setAttribute("aria-label", playing ? "暫停" : "播放");
  }

  function play() {
    if (timer !== null) return;
    timer = setInterval(function () {
      show(index + 1);
    }, INTERVAL_MS);
    setToggleLabel();
  }

  function pause() {
    if (timer !== null) {
      clearInterval(timer);
      timer = null;
    }
    setToggleLabel();
  }

  function restartIfPlaying() {
    if (timer === null) return;
    pause();
    play();
  }

  prevBtn.addEventListener("click", function () {
    show(index - 1);
    restartIfPlaying();
  });
  nextBtn.addEventListener("click", function () {
    show(index + 1);
    restartIfPlaying();
  });
  toggleBtn.addEventListener("click", function () {
    if (timer !== null) pause();
    else play();
  });
  gotoBtn.addEventListener("click", function () {
    var frame = frames[index];
    if (!frame || !frame.anchor) return;
    var target = document.getElementById(frame.anchor);
    if (window.location.hash !== "#steps") {
      window.location.hash = "steps";
    }
    if (!target) return;
    if (target.tagName === "DETAILS") target.open = true;
    if (typeof target.scrollIntoView === "function") {
      target.scrollIntoView({ block: "start" });
    }
  });

  function syncPlaying() {
    if (panel.hasAttribute("hidden")) pause();
    else play();
  }

  show(0);
  if (typeof MutationObserver === "function") {
    var observer = new MutationObserver(syncPlaying);
    observer.observe(panel, { attributes: true, attributeFilter: ["hidden"] });
  }
  syncPlaying();
})();
""".strip()


_INDEX_SCRIPT = """
(function () {
  function requireLocalServer() {
    if (!window.location.protocol || window.location.protocol === "file:") {
      window.alert("無法操作：請從主程式的「報告列表」開啟此頁（需本機服務）。");
      return false;
    }
    return true;
  }

  function postRunAction(runId, action) {
    return fetch("/api/runs/" + encodeURIComponent(runId) + "/" + action, { method: "POST" })
      .then(function (response) {
        return response.json().then(function (payload) {
          return { ok: response.ok && payload && payload.ok, payload: payload || {}, status: response.status };
        }).catch(function () {
          return { ok: false, payload: {}, status: response.status };
        });
      });
  }

  function formatSelectionSummary(items) {
    var labels = items.map(function (item) { return item.label; });
    var preview = labels.slice(0, 8).join("、");
    if (labels.length > 8) preview += "…（共 " + labels.length + " 筆）";
    return preview;
  }

  function initTabs() {
    var buttons = Array.prototype.slice.call(document.querySelectorAll(".tabs button[data-tab]"));
    var panels = Array.prototype.slice.call(document.querySelectorAll(".tab-panel[data-tab]"));
    if (!buttons.length || !panels.length) return;
    var allowed = { runs: true, smart: true, recordings: true };

    function activate(tabId) {
      var resolved = allowed[tabId] ? tabId : "runs";
      buttons.forEach(function (btn) {
        var active = btn.getAttribute("data-tab") === resolved;
        btn.classList.toggle("active", active);
        btn.setAttribute("aria-selected", active ? "true" : "false");
      });
      panels.forEach(function (panel) {
        var active = panel.getAttribute("data-tab") === resolved;
        if (active) panel.removeAttribute("hidden");
        else panel.setAttribute("hidden", "");
      });
      if (window.history && window.history.replaceState) {
        window.history.replaceState(null, "", "#" + resolved);
      } else {
        window.location.hash = resolved;
      }
    }

    buttons.forEach(function (btn) {
      btn.addEventListener("click", function () {
        activate(btn.getAttribute("data-tab") || "runs");
      });
    });

    var hash = (window.location.hash || "").replace(/^#/, "");
    activate(allowed[hash] ? hash : "runs");
  }

  function initPanel(panel) {
    var table = panel.querySelector("table.reports");
    if (!table || !table.tBodies.length) return;
    var tbody = table.tBodies[0];
    var headers = Array.prototype.slice.call(table.querySelectorAll("thead th"));
    var sortCol = -1;
    var sortAsc = true;
    var selectAll = panel.querySelector("input.select-all");
    var bulkCount = panel.querySelector(".bulk-count");
    var bulkBug = panel.querySelector("button.bulk-bug");
    var bulkDelete = panel.querySelector("button.bulk-delete");
    var intro = panel.querySelector("p.intro");
    var kind = panel.getAttribute("data-tab") || "runs";
    var bulkBusy = false;

    function cellValue(row, col) {
      var cell = row.cells[col];
      if (!cell) return "";
      if (cell.getAttribute("data-sort") != null) return cell.getAttribute("data-sort");
      return (cell.textContent || "").trim();
    }

    function isEmpty(value) {
      return value === "" || value === "—";
    }

    function compareRows(a, b, type) {
      var va = cellValue(a, sortCol);
      var vb = cellValue(b, sortCol);
      if (isEmpty(va) && isEmpty(vb)) return 0;
      if (isEmpty(va)) return 1;
      if (isEmpty(vb)) return -1;
      var cmp;
      if (type === "num") {
        cmp = parseFloat(va) - parseFloat(vb);
        if (isNaN(cmp)) cmp = 0;
      } else {
        cmp = va.localeCompare(vb, undefined, { numeric: true, sensitivity: "base" });
      }
      return sortAsc ? cmp : -cmp;
    }

    function applySort(col, ascending) {
      var th = headers[col];
      if (!th || th.classList.contains("no-sort")) return;
      var type = th.getAttribute("data-type") || "text";
      sortCol = col;
      sortAsc = ascending;
      headers.forEach(function (header) {
        header.removeAttribute("aria-sort");
      });
      th.setAttribute("aria-sort", sortAsc ? "ascending" : "descending");
      var rows = Array.prototype.slice.call(tbody.rows);
      rows.sort(function (a, b) { return compareRows(a, b, type); });
      rows.forEach(function (row) { tbody.appendChild(row); });
    }

    function isTimeColumn(th) {
      return (th.textContent || "").trim() === "時間";
    }

    headers.forEach(function (th, col) {
      if (th.classList.contains("no-sort")) return;
      th.classList.add("sortable");
      th.setAttribute("tabindex", "0");
      th.setAttribute("role", "columnheader");
      th.setAttribute("title", "點選排序");

      function sortByColumn() {
        if (sortCol === col) {
          applySort(col, !sortAsc);
        } else {
          // 時間：預設新→舊；其他欄位：預設升冪
          applySort(col, !isTimeColumn(th));
        }
      }

      th.addEventListener("click", sortByColumn);
      th.addEventListener("keydown", function (event) {
        if (event.key === "Enter" || event.key === " ") {
          event.preventDefault();
          sortByColumn();
        }
      });
    });

    // 預設依時間由新到舊
    var defaultTimeCol = -1;
    headers.forEach(function (th, col) {
      if (!th.classList.contains("no-sort") && isTimeColumn(th)) {
        defaultTimeCol = col;
      }
    });
    if (defaultTimeCol >= 0) {
      applySort(defaultTimeCol, false);
    }

    function introHelpText(count) {
      if (kind === "recordings") {
        return "共 " + count + " 筆錄製。勾選多筆後可批次回報或刪除（按住 Shift 可連續選取）；點選錄製名稱開啟事件紀錄；點選欄位標題可排序；🐛 可回報 bug；垃圾桶可刪除整份錄製資料夾。";
      }
      if (kind === "smart") {
        return "共 " + count + " 筆智能模式報告。勾選多筆後可批次回報或刪除（按住 Shift 可連續選取）；點選目標開啟步驟紀錄；點選欄位標題可排序；🐛 可回報 bug；垃圾桶可刪除整份報告資料夾。";
      }
      return "共 " + count + " 筆報告。勾選多筆後可批次回報或刪除（按住 Shift 可連續選取）；點選執行名稱開啟步驟紀錄；點選欄位標題可排序；🐛 可回報 bug；垃圾桶可刪除整份報告資料夾。";
    }

    function updateIntroCount() {
      if (!intro) return;
      intro.textContent = introHelpText(tbody.rows.length);
    }

    function selectedCheckboxes() {
      return Array.prototype.slice.call(tbody.querySelectorAll("input.select-run:checked"));
    }

    function syncRowSelected(checkbox) {
      var row = checkbox.closest("tr");
      if (!row) return;
      if (checkbox.checked) row.classList.add("selected");
      else row.classList.remove("selected");
    }

    function updateBulkBar() {
      var selected = selectedCheckboxes();
      var count = selected.length;
      var total = tbody.querySelectorAll("input.select-run").length;
      if (bulkCount) bulkCount.textContent = "已選 " + count + " 筆";
      if (bulkBug) bulkBug.disabled = bulkBusy || count === 0;
      if (bulkDelete) bulkDelete.disabled = bulkBusy || count === 0;
      if (selectAll) {
        selectAll.checked = total > 0 && count === total;
        selectAll.indeterminate = count > 0 && count < total;
        selectAll.disabled = bulkBusy || total === 0;
      }
    }

    function setBulkBusy(busy) {
      bulkBusy = busy;
      Array.prototype.slice.call(tbody.querySelectorAll("input.select-run")).forEach(function (cb) {
        cb.disabled = busy;
      });
      updateBulkBar();
    }

    function getSelectedItems() {
      return selectedCheckboxes().map(function (cb) {
        return {
          checkbox: cb,
          runId: cb.getAttribute("data-run-id") || "",
          label: cb.getAttribute("data-run-label") || cb.getAttribute("data-run-id") || "",
          row: cb.closest("tr"),
        };
      }).filter(function (item) { return !!item.runId; });
    }

    var rangeAnchor = null;

    function runCheckboxes() {
      return Array.prototype.slice.call(tbody.querySelectorAll("input.select-run"));
    }

    function setRunChecked(checkbox, checked) {
      if (!checkbox || checkbox.disabled) return;
      checkbox.checked = checked;
      syncRowSelected(checkbox);
    }

    function selectRunRange(fromCheckbox, toCheckbox, checked) {
      var boxes = runCheckboxes();
      var start = boxes.indexOf(fromCheckbox);
      var end = boxes.indexOf(toCheckbox);
      if (start < 0 || end < 0) return false;
      var lo = Math.min(start, end);
      var hi = Math.max(start, end);
      for (var i = lo; i <= hi; i++) setRunChecked(boxes[i], checked);
      updateBulkBar();
      return true;
    }

    table.addEventListener("selectstart", function (event) {
      if (event.shiftKey) event.preventDefault();
    });

    Array.prototype.slice.call(tbody.querySelectorAll("input.select-run")).forEach(function (cb) {
      syncRowSelected(cb);
      cb.addEventListener("change", function () {
        syncRowSelected(cb);
        updateBulkBar();
      });
      cb.addEventListener("click", function (event) {
        event.stopPropagation();
        if (bulkBusy || cb.disabled) return;
        if (event.shiftKey && rangeAnchor && rangeAnchor !== cb && rangeAnchor.isConnected) {
          selectRunRange(rangeAnchor, cb, cb.checked);
        }
        rangeAnchor = cb;
      });
    });

    tbody.addEventListener("click", function (event) {
      if (!event.shiftKey || bulkBusy) return;
      if (event.target.closest("button, input")) return;
      var row = event.target.closest("tr");
      if (!row || !tbody.contains(row)) return;
      var checkbox = row.querySelector("input.select-run");
      if (!checkbox || checkbox.disabled) return;
      event.preventDefault();
      setRunChecked(checkbox, true);
      if (rangeAnchor && rangeAnchor !== checkbox && rangeAnchor.isConnected) {
        selectRunRange(rangeAnchor, checkbox, true);
      } else {
        updateBulkBar();
      }
      rangeAnchor = checkbox;
    });

    if (selectAll) {
      selectAll.addEventListener("click", function (event) {
        event.stopPropagation();
      });
      selectAll.addEventListener("change", function () {
        var checked = selectAll.checked;
        Array.prototype.slice.call(tbody.querySelectorAll("input.select-run")).forEach(function (cb) {
          if (cb.disabled) return;
          cb.checked = checked;
          syncRowSelected(cb);
        });
        updateBulkBar();
      });
    }

    if (bulkBug) {
      bulkBug.addEventListener("click", function (event) {
        event.preventDefault();
        var items = getSelectedItems();
        if (!items.length) return;
        var summary = formatSelectionSummary(items);
        if (!window.confirm("確定回報選取的 " + items.length + " 筆報告？\\n" + summary + "\\n將壓縮各執行資料夾並複製到 \\\\\\\\192.168.0.9\\\\Joseph\\\\CUA-BUG。")) {
          return;
        }
        if (!requireLocalServer()) return;
        setBulkBusy(true);
        var okCount = 0;
        var failures = [];
        var chain = Promise.resolve();
        items.forEach(function (item) {
          chain = chain.then(function () {
            return postRunAction(item.runId, "bug").then(function (result) {
              if (result.ok) {
                okCount += 1;
              } else {
                var message = (result.payload && result.payload.error) || ("HTTP " + result.status);
                failures.push(item.label + "：" + message);
              }
            }).catch(function () {
              failures.push(item.label + "：無法連線本機服務");
            });
          });
        });
        chain.then(function () {
          setBulkBusy(false);
          var lines = ["成功 " + okCount + " / 失敗 " + failures.length];
          if (failures.length) lines = lines.concat(failures.slice(0, 10));
          if (failures.length > 10) lines.push("…其餘 " + (failures.length - 10) + " 筆略");
          window.alert(lines.join("\\n"));
        });
      });
    }

    if (bulkDelete) {
      bulkDelete.addEventListener("click", function (event) {
        event.preventDefault();
        var items = getSelectedItems();
        if (!items.length) return;
        var summary = formatSelectionSummary(items);
        if (!window.confirm("確定刪除選取的 " + items.length + " 筆報告？\\n" + summary + "\\n將刪除整個資料夾，且無法復原。")) {
          return;
        }
        if (!requireLocalServer()) return;
        setBulkBusy(true);
        var failures = [];
        var dropped = false;
        var chain = Promise.resolve();
        items.forEach(function (item) {
          chain = chain.then(function () {
            return postRunAction(item.runId, "delete").then(function (result) {
              if (result.ok) {
                if (item.row && item.row.parentNode) item.row.parentNode.removeChild(item.row);
              } else {
                var message = (result.payload && result.payload.error) || ("HTTP " + result.status);
                failures.push(item.label + "：" + message);
              }
            }).catch(function () {
              dropped = true;
            });
          });
        });
        chain.then(function () {
          if (dropped || !tbody.rows.length) {
            window.location.reload();
            return;
          }
          setBulkBusy(false);
          updateIntroCount();
          updateBulkBar();
          if (failures.length) {
            var lines = ["部分刪除失敗（" + failures.length + " 筆）："].concat(failures.slice(0, 10));
            if (failures.length > 10) lines.push("…其餘 " + (failures.length - 10) + " 筆略");
            window.alert(lines.join("\\n"));
          }
        });
      });
    }

    Array.prototype.slice.call(panel.querySelectorAll("button.bug-run")).forEach(function (btn) {
      btn.addEventListener("click", function (event) {
        event.preventDefault();
        event.stopPropagation();
        var runId = btn.getAttribute("data-run-id") || "";
        if (!runId) return;
        var label = btn.getAttribute("data-run-label") || runId;
        if (!window.confirm("確定回報「" + label + "」？\\n將壓縮該執行資料夾並複製到 \\\\\\\\192.168.0.9\\\\Joseph\\\\CUA-BUG。")) {
          return;
        }
        if (!requireLocalServer()) return;
        btn.disabled = true;
        postRunAction(runId, "bug")
          .then(function (result) {
            btn.disabled = false;
            if (!result.ok) {
              var message = (result.payload && result.payload.error) || ("HTTP " + result.status);
              window.alert("回報失敗：" + message);
              return;
            }
            var copied = (result.payload && result.payload.copied_to) || "";
            window.alert(copied ? ("已複製到：\\n" + copied) : "已壓縮並複製到 bug 分享資料夾。");
          })
          .catch(function () {
            window.alert("無法回報：請從主程式的「報告列表」開啟此頁（需本機服務）。");
            btn.disabled = false;
          });
      });
    });

    Array.prototype.slice.call(panel.querySelectorAll("button.delete-run")).forEach(function (btn) {
      btn.addEventListener("click", function (event) {
        event.preventDefault();
        event.stopPropagation();
        var runId = btn.getAttribute("data-run-id") || "";
        if (!runId) return;
        var label = btn.getAttribute("data-run-label") || runId;
        if (!window.confirm("確定刪除報告「" + label + "」？\\n將刪除整個資料夾，且無法復原。")) {
          return;
        }
        if (!requireLocalServer()) return;
        btn.disabled = true;
        postRunAction(runId, "delete")
          .then(function (result) {
            if (!result.ok) {
              var message = (result.payload && result.payload.error) || ("HTTP " + result.status);
              window.alert("刪除失敗：" + message);
              btn.disabled = false;
              return;
            }
            var row = btn.closest("tr");
            if (row && row.parentNode) row.parentNode.removeChild(row);
            if (!tbody.rows.length) {
              window.location.reload();
              return;
            }
            updateIntroCount();
            updateBulkBar();
          })
          .catch(function () {
            window.location.reload();
          });
      });
    });

    updateBulkBar();
  }

  initTabs();
  Array.prototype.slice.call(document.querySelectorAll(".tab-panel")).forEach(initPanel);
})();
""".strip()
