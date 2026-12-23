"""Inline JavaScript for the recording step editor page."""

from __future__ import annotations




_RECORDING_SCRIPT = """
(function () {
  function copyText(text) {
    if (navigator.clipboard && navigator.clipboard.writeText) {
      return navigator.clipboard.writeText(text);
    }
    return new Promise(function (resolve, reject) {
      var area = document.createElement("textarea");
      area.value = text;
      area.setAttribute("readonly", "");
      area.style.position = "fixed";
      area.style.left = "-9999px";
      document.body.appendChild(area);
      area.select();
      try {
        if (!document.execCommand("copy")) {
          reject(new Error("copy failed"));
          return;
        }
        resolve();
      } catch (err) {
        reject(err);
      } finally {
        document.body.removeChild(area);
      }
    });
  }

  function flashCopied(btn) {
    var previous = btn.textContent;
    btn.textContent = "已複製";
    btn.classList.add("copied");
    window.setTimeout(function () {
      btn.textContent = previous;
      btn.classList.remove("copied");
    }, 1200);
  }

  function instructionCopyText(btn) {
    var instruction = btn.getAttribute("data-instruction") || "";
    if (!instruction) return "";
    var useOutcome = btn.getAttribute("data-use-expected-outcome") === "1";
    var outcome = (btn.getAttribute("data-expected-outcome") || "").trim();
    if (!useOutcome || !outcome) return instruction;
    return instruction + "\\n# expected_outcome: " + outcome;
  }

  Array.prototype.slice.call(document.querySelectorAll("button.copy-instruction")).forEach(function (btn) {
    btn.addEventListener("click", function (event) {
      event.preventDefault();
      event.stopPropagation();
      var text = instructionCopyText(btn);
      if (!text) return;
      copyText(text).then(function () {
        flashCopied(btn);
      }).catch(function () {
        window.alert("無法複製指令，請手動選取文字。");
      });
    });
  });

  Array.prototype.slice.call(document.querySelectorAll("button.delete-instruction")).forEach(function (btn) {
    btn.addEventListener("click", function (event) {
      event.preventDefault();
      event.stopPropagation();
      var group = btn.closest(".instruction-group");
      if (!group) return;
      if (window.location.protocol === "file:") {
        window.alert("無法刪除：請從主程式的「報告列表」開啟此頁（需本機服務）。");
        return;
      }
      var runId = group.getAttribute("data-run-id") || "";
      var eventIndex = group.getAttribute("data-event-index") || "";
      var titleEl = group.querySelector(".instruction-title");
      var label = titleEl ? (titleEl.textContent || "").trim() : "";
      if (!runId || !eventIndex) {
        window.alert("缺少事件資訊。");
        return;
      }
      var confirmText = label
        ? ("確定刪除指令「" + label + "」？\\n將無法復原。")
        : "確定刪除此筆指令？\\n將無法復原。";
      if (!window.confirm(confirmText)) return;
      btn.disabled = true;
      fetch("/api/runs/" + encodeURIComponent(runId) + "/events/" + encodeURIComponent(eventIndex) + "/delete", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: "{}"
      })
        .then(function (response) {
          return response.json().then(function (payload) {
            return { ok: response.ok, payload: payload };
          });
        })
        .then(function (result) {
          if (!result.ok || !result.payload || !result.payload.ok) {
            btn.disabled = false;
            var err = (result.payload && result.payload.error) || "刪除失敗";
            window.alert(err);
            return;
          }
          window.location.reload();
        })
        .catch(function () {
          btn.disabled = false;
          window.alert("無法連線主程式，請確認主程式正在執行。");
        });
    });
  });

  (function initStepSelection() {
    var selectAll = document.querySelector("input.select-all-steps");
    var bulkCount = document.querySelector(".bulk-step-count");
    var bulkDelete = document.querySelector("button.bulk-delete-steps");
    var stepChecks = Array.prototype.slice.call(document.querySelectorAll("input.select-step"));
    var bulkBusy = false;

    function syncGroupSelected(checkbox) {
      var group = checkbox.closest(".instruction-group");
      if (!group) return;
      if (checkbox.checked) group.classList.add("selected");
      else group.classList.remove("selected");
    }

    function updateBulkBar() {
      var selected = stepChecks.filter(function (cb) { return cb.checked; });
      var count = selected.length;
      var total = stepChecks.length;
      if (bulkCount) bulkCount.textContent = "已選 " + count + " 筆";
      if (bulkDelete) bulkDelete.disabled = bulkBusy || count === 0;
      if (selectAll) {
        selectAll.disabled = bulkBusy || total === 0;
        selectAll.checked = total > 0 && count === total;
        selectAll.indeterminate = count > 0 && count < total;
      }
      stepChecks.forEach(function (cb) { cb.disabled = bulkBusy; });
    }

    function setBulkBusy(busy) {
      bulkBusy = busy;
      updateBulkBar();
      Array.prototype.slice.call(document.querySelectorAll("button.delete-instruction")).forEach(function (btn) {
        btn.disabled = busy;
      });
    }

    stepChecks.forEach(function (checkbox) {
      checkbox.addEventListener("click", function (event) {
        event.stopPropagation();
      });
      checkbox.addEventListener("change", function () {
        syncGroupSelected(checkbox);
        updateBulkBar();
      });
      syncGroupSelected(checkbox);
    });

    if (selectAll) {
      selectAll.addEventListener("change", function () {
        var checked = !!selectAll.checked;
        stepChecks.forEach(function (cb) {
          cb.checked = checked;
          syncGroupSelected(cb);
        });
        updateBulkBar();
      });
    }

    if (bulkDelete) {
      bulkDelete.addEventListener("click", function (event) {
        event.preventDefault();
        if (window.location.protocol === "file:") {
          window.alert("無法刪除：請從主程式的「報告列表」開啟此頁（需本機服務）。");
          return;
        }
        var selected = stepChecks.filter(function (cb) { return cb.checked; });
        if (!selected.length) return;
        var runId = toolbarRunId();
        if (!runId) {
          var firstGroup = selected[0].closest(".instruction-group");
          runId = firstGroup ? (firstGroup.getAttribute("data-run-id") || "") : "";
        }
        if (!runId) {
          window.alert("缺少事件資訊。");
          return;
        }
        var indices = [];
        var labels = [];
        selected.forEach(function (cb) {
          var group = cb.closest(".instruction-group");
          if (!group) return;
          var idx = parseInt(group.getAttribute("data-event-index") || "", 10);
          if (!Number.isFinite(idx)) return;
          indices.push(idx);
          var titleEl = group.querySelector(".instruction-title");
          var label = titleEl ? (titleEl.textContent || "").trim() : ("#" + idx);
          if (label) labels.push(label);
        });
        if (!indices.length) {
          window.alert("缺少事件資訊。");
          return;
        }
        var summary = labels.slice(0, 8).join("、");
        if (labels.length > 8) summary += "…等 " + labels.length + " 筆";
        var confirmText = "確定刪除選取的 " + indices.length + " 筆步驟？\\n"
          + summary + "\\n將無法復原。";
        if (!window.confirm(confirmText)) return;
        setBulkBusy(true);
        fetch("/api/runs/" + encodeURIComponent(runId) + "/events/delete", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ event_indices: indices })
        })
          .then(function (response) {
            return response.json().then(function (payload) {
              return { ok: response.ok, payload: payload };
            });
          })
          .then(function (result) {
            if (!result.ok || !result.payload || !result.payload.ok) {
              setBulkBusy(false);
              var err = (result.payload && result.payload.error) || "刪除失敗";
              window.alert(err);
              return;
            }
            window.location.reload();
          })
          .catch(function () {
            setBulkBusy(false);
            window.alert("無法連線主程式，請確認主程式正在執行。");
          });
      });
    }

    updateBulkBar();
  })();

  Array.prototype.slice.call(document.querySelectorAll("button.collapse-instruction")).forEach(function (btn) {
    btn.addEventListener("click", function (event) {
      event.preventDefault();
      event.stopPropagation();
      var group = btn.closest(".instruction-group");
      if (!group) return;
      group.open = false;
      var summary = group.querySelector("summary");
      if (summary && typeof summary.scrollIntoView === "function") {
        summary.scrollIntoView({ block: "nearest", behavior: "smooth" });
      }
    });
  });

  var copyAll = document.querySelector("button.copy-all-instructions");
  if (copyAll) {
    copyAll.addEventListener("click", function () {
      var lines = Array.prototype.slice
        .call(document.querySelectorAll("button.copy-instruction[data-instruction]"))
        .map(function (btn) { return instructionCopyText(btn); })
        .filter(function (text) { return !!text; });
      if (!lines.length) return;
      copyText(lines.join("\\n")).then(function () {
        flashCopied(copyAll);
      }).catch(function () {
        window.alert("無法複製指令，請手動選取文字。");
      });
    });
  }

  var renameBtn = document.querySelector("button.rename-recording");
  if (renameBtn) {
    renameBtn.addEventListener("click", function () {
      if (window.location.protocol === "file:") {
        window.alert("無法重新命名：請從主程式的「報告列表」開啟此頁（需本機服務）。");
        return;
      }
      var runId = toolbarRunId();
      if (!runId) {
        window.alert("缺少錄製資訊。");
        return;
      }
      var nextName = window.prompt("重新命名錄製資料夾：", runId);
      if (nextName == null) return;
      nextName = String(nextName).trim();
      if (!nextName || nextName === runId) return;
      renameBtn.disabled = true;
      fetch("/api/runs/" + encodeURIComponent(runId) + "/rename", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ name: nextName })
      })
        .then(function (response) {
          return response.json().then(function (payload) {
            return { ok: response.ok && payload && payload.ok, payload: payload || {} };
          }).catch(function () {
            return { ok: false, payload: {} };
          });
        })
        .then(function (result) {
          renameBtn.disabled = false;
          if (!result.ok) {
            window.alert((result.payload && result.payload.error) || "重新命名失敗。");
            return;
          }
          var newId = (result.payload && result.payload.new_id) || nextName;
          window.location.href = "../" + encodeURIComponent(newId) + "/recording_steps.html";
        })
        .catch(function () {
          renameBtn.disabled = false;
          window.alert("無法連線主程式，請確認主程式正在執行。");
        });
    });
  }

  function setLandmarksStatus(panel, text, isError, isPending) {
    var status = panel.querySelector(".landmarks-status");
    if (!status) return;
    status.textContent = text || "";
    if (isError) status.classList.add("error");
    else status.classList.remove("error");
    if (isPending) status.classList.add("pending");
    else status.classList.remove("pending");
  }

  function selectedHints(panel, group) {
    return Array.prototype.slice
      .call(panel.querySelectorAll('input[data-landmark-group="' + group + '"]:checked'))
      .map(function (input) {
        var side = input.getAttribute("data-side");
        return {
          label: input.getAttribute("data-label") || "",
          side: side === "" || side == null ? null : side
        };
      })
      .filter(function (item) { return !!item.label; });
  }

  function selectedPrimaryIndex(panel, group) {
    var checked = panel.querySelector(
      'input[type="radio"][data-primary-group="' + group + '"]:checked'
    );
    if (!checked) return null;
    var raw = checked.getAttribute("data-primary-index");
    if (raw == null || raw === "") return null;
    var value = parseInt(raw, 10);
    return Number.isFinite(value) ? value : null;
  }

  function landmarkSelectionSnapshot(panel, kind) {
    var snap = {
      selected: selectedHints(panel, "start"),
      primary_index: selectedPrimaryIndex(panel, "start")
    };
    if (kind === "drag") {
      snap.selected_end = selectedHints(panel, "end");
      snap.primary_end_index = selectedPrimaryIndex(panel, "end");
    }
    return JSON.stringify(snap);
  }

  function landmarksPanelKind(panel) {
    var group = panel.closest(".instruction-group");
    return group ? (group.getAttribute("data-kind") || "") : "";
  }

  function syncLandmarksDirty(panel, options) {
    options = options || {};
    var btn = panel.querySelector("button.apply-landmarks");
    var kind = landmarksPanelKind(panel);
    var baseline = panel.getAttribute("data-baseline") || "";
    var current = landmarkSelectionSnapshot(panel, kind);
    var dirty = current !== baseline;
    var applying = panel.getAttribute("data-applying") === "1";
    if (dirty) panel.classList.add("is-dirty");
    else panel.classList.remove("is-dirty");
    if (btn) {
      if (dirty) btn.classList.add("dirty");
      else btn.classList.remove("dirty");
      if (!applying) btn.disabled = !dirty;
    }
    if (options.skipStatus) return dirty;
    var status = panel.querySelector(".landmarks-status");
    var text = status ? (status.textContent || "") : "";
    if (status && status.classList.contains("error")) return dirty;
    if (text === "套用中…" || text === "已套用") return dirty;
    if (dirty) setLandmarksStatus(panel, "尚未套用", false, true);
    else if (text === "尚未套用") setLandmarksStatus(panel, "", false, false);
    return dirty;
  }

  function rememberLandmarksBaseline(panel) {
    var kind = landmarksPanelKind(panel);
    panel.setAttribute("data-baseline", landmarkSelectionSnapshot(panel, kind));
    syncLandmarksDirty(panel, { skipStatus: true });
  }

  function applyLandmarks(btn) {
      var panel = btn.closest(".landmarks");
      var group = btn.closest(".instruction-group");
      if (!panel || !group) return;
      if (panel.getAttribute("data-applying") === "1") return;
      if (window.location.protocol === "file:") {
        setLandmarksStatus(panel, "請透過主程式開啟報告以套用地標。", true, false);
        return;
      }
      var runId = group.getAttribute("data-run-id") || "";
      var eventIndex = group.getAttribute("data-event-index") || "";
      var kind = group.getAttribute("data-kind") || "";
      if (!runId || !eventIndex) {
        setLandmarksStatus(panel, "缺少事件資訊。", true, false);
        return;
      }
      if (!syncLandmarksDirty(panel, { skipStatus: true })) return;
      var body = { selected: selectedHints(panel, "start") };
      if (kind === "drag") {
        body.selected_end = selectedHints(panel, "end");
      }
      var primaryIndex = selectedPrimaryIndex(panel, "start");
      if (primaryIndex != null) body.primary_index = primaryIndex;
      if (kind === "drag") {
        var primaryEndIndex = selectedPrimaryIndex(panel, "end");
        if (primaryEndIndex != null) body.primary_end_index = primaryEndIndex;
      }
      panel.setAttribute("data-applying", "1");
      btn.disabled = true;
      setLandmarksStatus(panel, "套用中…", false, false);
      fetch("/api/runs/" + encodeURIComponent(runId) + "/events/" + encodeURIComponent(eventIndex) + "/landmarks", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body)
      })
        .then(function (response) {
          return response.json().then(function (payload) {
            return { ok: response.ok, payload: payload };
          });
        })
        .then(function (result) {
          panel.removeAttribute("data-applying");
          if (!result.ok || !result.payload || !result.payload.ok) {
            var err = (result.payload && result.payload.error) || "套用失敗";
            setLandmarksStatus(panel, err, true, false);
            syncLandmarksDirty(panel, { skipStatus: true });
            return;
          }
          if (result.payload.rebuilt) {
            window.location.reload();
            return;
          }
          var instruction = result.payload.instruction || "";
          var title = group.querySelector(".instruction-title");
          if (title) title.textContent = instruction;
          var copyBtn = group.querySelector("button.copy-instruction");
          if (copyBtn) copyBtn.setAttribute("data-instruction", instruction);
          rememberLandmarksBaseline(panel);
          btn.classList.add("applied");
          setLandmarksStatus(panel, "已套用", false, false);
          syncLandmarksDirty(panel, { skipStatus: true });
          window.setTimeout(function () {
            btn.classList.remove("applied");
            var status = panel.querySelector(".landmarks-status");
            if (status && status.textContent === "已套用") {
              setLandmarksStatus(panel, "", false, false);
            }
          }, 1200);
        })
        .catch(function () {
          panel.removeAttribute("data-applying");
          setLandmarksStatus(panel, "無法連線主程式，請確認主程式正在執行。", true, false);
          syncLandmarksDirty(panel, { skipStatus: true });
        });
  }

  Array.prototype.slice.call(document.querySelectorAll(".landmarks")).forEach(function (panel) {
    rememberLandmarksBaseline(panel);
    syncLandmarksDirty(panel);
    panel.addEventListener("change", function (event) {
      var target = event.target;
      if (!target || !target.matches) return;
      if (
        !target.matches('input[data-landmark-group]') &&
        !target.matches('input[data-primary-group]')
      ) {
        return;
      }
      syncLandmarksDirty(panel);
    });
    panel.addEventListener("keydown", function (event) {
      if (event.key !== "Enter" || !(event.ctrlKey || event.metaKey)) return;
      event.preventDefault();
      event.stopPropagation();
      var btn = panel.querySelector("button.apply-landmarks");
      if (btn) applyLandmarks(btn);
    });
  });

  Array.prototype.slice.call(document.querySelectorAll("button.apply-landmarks")).forEach(function (btn) {
    btn.addEventListener("click", function (event) {
      event.preventDefault();
      event.stopPropagation();
      applyLandmarks(btn);
    });
  });

  Array.prototype.slice.call(document.querySelectorAll("button.rerun-yolo-ocr")).forEach(function (btn) {
    btn.addEventListener("click", function (event) {
      event.preventDefault();
      event.stopPropagation();
      var panel = btn.closest(".vision-retry");
      var group = btn.closest(".instruction-group");
      if (!panel || !group) return;
      var status = panel.querySelector(".vision-retry-status");
      function setStatus(text, isError) {
        if (!status) return;
        status.textContent = text || "";
        if (isError) status.classList.add("error");
        else status.classList.remove("error");
      }
      if (window.location.protocol === "file:") {
        setStatus("請透過主程式開啟報告以重新偵測。", true);
        return;
      }
      var runId = group.getAttribute("data-run-id") || "";
      var eventIndex = group.getAttribute("data-event-index") || "";
      if (!runId || !eventIndex) {
        setStatus("缺少事件資訊。", true);
        return;
      }
      btn.disabled = true;
      setStatus("偵測中…可能需要數十秒。", false);
      fetch("/api/runs/" + encodeURIComponent(runId) + "/events/" + encodeURIComponent(eventIndex) + "/yolo_ocr", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: "{}"
      })
        .then(function (response) {
          return response.json().then(function (payload) {
            return { ok: response.ok, payload: payload };
          });
        })
        .then(function (result) {
          if (!result.ok || !result.payload || !result.payload.ok) {
            btn.disabled = false;
            var err = (result.payload && result.payload.error) || "重新偵測失敗";
            setStatus(err, true);
            return;
          }
          window.location.reload();
        })
        .catch(function () {
          btn.disabled = false;
          setStatus("無法連線主程式，請確認主程式正在執行。", true);
        });
    });
  });

  Array.prototype.slice.call(document.querySelectorAll(".pick-target")).forEach(function (panel) {
    var filter = panel.querySelector(".pick-target-filter");
    var list = panel.querySelector(".pick-target-list");
    var applyBtn = panel.querySelector("button.apply-pick-target");
    var status = panel.querySelector(".pick-target-status");
    function setPickStatus(text, isError) {
      if (!status) return;
      status.textContent = text || "";
      if (isError) status.classList.add("error");
      else status.classList.remove("error");
    }
    function selectedPickIndex() {
      var checked = panel.querySelector('input[type="radio"][name^="pick-target-"]:checked');
      if (!checked) return null;
      var raw = checked.getAttribute("data-primary-index");
      var index = parseInt(raw || "", 10);
      return Number.isFinite(index) ? index : null;
    }
    function syncPickApply() {
      if (!applyBtn || panel.getAttribute("data-applying") === "1") return;
      applyBtn.disabled = selectedPickIndex() == null;
    }
    if (filter && list) {
      filter.addEventListener("input", function () {
        var q = (filter.value || "").trim().toLowerCase();
        Array.prototype.slice.call(list.querySelectorAll("li")).forEach(function (li) {
          var label = (li.getAttribute("data-filter") || "").toLowerCase();
          li.hidden = Boolean(q) && label.indexOf(q) === -1;
        });
      });
    }
    panel.addEventListener("change", function (event) {
      var target = event.target;
      if (!target || !target.matches('input[type="radio"][name^="pick-target-"]')) return;
      syncPickApply();
      setPickStatus("", false);
    });
    syncPickApply();
    if (applyBtn) {
      applyBtn.addEventListener("click", function (event) {
        event.preventDefault();
        event.stopPropagation();
        var group = panel.closest(".instruction-group");
        if (!group) return;
        if (window.location.protocol === "file:") {
          setPickStatus("請透過主程式開啟報告以設定點擊目標。", true);
          return;
        }
        var runId = group.getAttribute("data-run-id") || "";
        var eventIndex = group.getAttribute("data-event-index") || "";
        var primaryIndex = selectedPickIndex();
        if (!runId || !eventIndex) {
          setPickStatus("缺少事件資訊。", true);
          return;
        }
        if (primaryIndex == null) {
          setPickStatus("請先選取一個目標。", true);
          return;
        }
        panel.setAttribute("data-applying", "1");
        applyBtn.disabled = true;
        setPickStatus("設定中…可能需要數十秒。", false);
        fetch("/api/runs/" + encodeURIComponent(runId) + "/events/" + encodeURIComponent(eventIndex) + "/pick_target", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ primary_index: primaryIndex })
        })
          .then(function (response) {
            return response.json().then(function (payload) {
              return { ok: response.ok, payload: payload };
            });
          })
          .then(function (result) {
            panel.removeAttribute("data-applying");
            if (!result.ok || !result.payload || !result.payload.ok) {
              syncPickApply();
              var err = (result.payload && result.payload.error) || "設定失敗";
              setPickStatus(err, true);
              return;
            }
            window.location.reload();
          })
          .catch(function () {
            panel.removeAttribute("data-applying");
            syncPickApply();
            setPickStatus("無法連線主程式，請確認主程式正在執行。", true);
          });
      });
    }
  });

  function setTypedTextStatus(panel, text, isError) {
    var status = panel.querySelector(".typed-text-status");
    if (!status) return;
    status.textContent = text || "";
    if (isError) status.classList.add("error");
    else status.classList.remove("error");
  }

  Array.prototype.slice.call(document.querySelectorAll("button.apply-typed-text")).forEach(function (btn) {
    btn.addEventListener("click", function (event) {
      event.preventDefault();
      event.stopPropagation();
      applyTypedText(btn);
    });
  });

  function syncTypedTextChoiceSelection(panel, text) {
    var matched = false;
    Array.prototype.slice.call(panel.querySelectorAll("button.typed-text-choice")).forEach(function (choice) {
      var choiceText = choice.getAttribute("data-text") || "";
      var selected = choiceText === text;
      if (selected) matched = true;
      if (selected) choice.classList.add("selected");
      else choice.classList.remove("selected");
    });
    if (matched) {
      var selectedBtn = panel.querySelector("button.typed-text-choice.selected");
      if (selectedBtn) {
        panel.setAttribute("data-selected-source", selectedBtn.getAttribute("data-source") || "");
      }
    }
    return matched;
  }

  function selectTypedTextChoice(panel, choice) {
    Array.prototype.slice.call(panel.querySelectorAll("button.typed-text-choice")).forEach(function (btn) {
      if (btn === choice) btn.classList.add("selected");
      else btn.classList.remove("selected");
    });
    if (choice) {
      panel.setAttribute("data-selected-source", choice.getAttribute("data-source") || "");
    }
  }

  function selectedTypedTextChoice(panel) {
    return panel.querySelector("button.typed-text-choice.selected");
  }

  function updateTypedTextChoiceLabel(choice, text) {
    if (!choice) return;
    var source = choice.getAttribute("data-source") || "";
    var label = source === "recorded" ? "鍵盤" : "OCR";
    choice.setAttribute("data-text", text);
    choice.textContent = label + "：" + text;
    choice.setAttribute("title", "使用" + label);
  }

  Array.prototype.slice.call(document.querySelectorAll("button.typed-text-choice")).forEach(function (btn) {
    btn.addEventListener("click", function (event) {
      event.preventDefault();
      event.stopPropagation();
      var panel = btn.closest(".typed-text");
      if (!panel) return;
      var input = panel.querySelector(".typed-text-input");
      if (!input) return;
      input.value = btn.getAttribute("data-text") || "";
      selectTypedTextChoice(panel, btn);
      setTypedTextStatus(panel, "", false);
    });
  });

  Array.prototype.slice.call(document.querySelectorAll(".typed-text-input")).forEach(function (input) {
    input.addEventListener("keydown", function (event) {
      if (event.key !== "Enter") return;
      event.preventDefault();
      event.stopPropagation();
      var panel = input.closest(".typed-text");
      var btn = panel ? panel.querySelector("button.apply-typed-text") : null;
      if (btn) applyTypedText(btn);
    });
    input.addEventListener("input", function () {
      var panel = input.closest(".typed-text");
      if (!panel) return;
      // Keep OCR / 鍵盤 sticky selection while editing so Apply can update that source.
      setTypedTextStatus(panel, "", false);
    });
  });

  function applyTypedText(btn) {
      var panel = btn.closest(".typed-text");
      var group = btn.closest(".instruction-group");
      if (!panel || !group) return;
      var input = panel.querySelector(".typed-text-input");
      if (!input) return;
      if (window.location.protocol === "file:") {
        setTypedTextStatus(panel, "請透過主程式開啟報告以修改文字。", true);
        return;
      }
      var runId = group.getAttribute("data-run-id") || "";
      var eventIndex = group.getAttribute("data-event-index") || "";
      if (!runId || !eventIndex) {
        setTypedTextStatus(panel, "缺少事件資訊。", true);
        return;
      }
      var text = input.value || "";
      var selected = selectedTypedTextChoice(panel);
      var source = selected
        ? (selected.getAttribute("data-source") || "")
        : (panel.getAttribute("data-selected-source") || "");
      var choiceText = selected ? (selected.getAttribute("data-text") || "") : "";
      var body = { text: text };
      if (source === "ocr" || source === "recorded") {
        body.source = source;
        if (choiceText) body.choice_text = choiceText;
      }
      btn.disabled = true;
      setTypedTextStatus(panel, "套用中…", false);
      fetch("/api/runs/" + encodeURIComponent(runId) + "/events/" + encodeURIComponent(eventIndex) + "/text", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body)
      })
        .then(function (response) {
          return response.json().then(function (payload) {
            return { ok: response.ok, payload: payload };
          });
        })
        .then(function (result) {
          btn.disabled = false;
          if (!result.ok || !result.payload || !result.payload.ok) {
            var err = (result.payload && result.payload.error) || "套用失敗";
            setTypedTextStatus(panel, err, true);
            return;
          }
          var instruction = result.payload.instruction || "";
          var saved = result.payload.text || "";
          input.value = saved;
          if (selected) {
            updateTypedTextChoiceLabel(selected, saved);
            selectTypedTextChoice(panel, selected);
          } else {
            syncTypedTextChoiceSelection(panel, saved);
          }
          var title = group.querySelector(".instruction-title");
          if (title && instruction) title.textContent = instruction;
          var copyBtn = group.querySelector("button.copy-instruction");
          if (copyBtn && instruction) copyBtn.setAttribute("data-instruction", instruction);
          btn.classList.add("applied");
          setTypedTextStatus(panel, "已套用", false);
          window.setTimeout(function () {
            btn.classList.remove("applied");
          }, 1200);
        })
        .catch(function () {
          btn.disabled = false;
          setTypedTextStatus(panel, "無法連線主程式，請確認主程式正在執行。", true);
        });
  }

  function setExpectedOutcomeStatus(panel, text, isError) {
    var status = panel.querySelector(".expected-outcome-status");
    if (!status) return;
    status.textContent = text || "";
    if (isError) status.classList.add("error");
    else status.classList.remove("error");
  }

  Array.prototype.slice.call(document.querySelectorAll("button.apply-expected-outcome")).forEach(function (btn) {
    btn.addEventListener("click", function (event) {
      event.preventDefault();
      event.stopPropagation();
      applyExpectedOutcome(btn);
    });
  });

  Array.prototype.slice.call(document.querySelectorAll(".expected-outcome-input")).forEach(function (input) {
    input.addEventListener("keydown", function (event) {
      if (!(event.key === "Enter" && (event.ctrlKey || event.metaKey))) return;
      event.preventDefault();
      event.stopPropagation();
      var panel = input.closest(".expected-outcome");
      var btn = panel ? panel.querySelector("button.apply-expected-outcome") : null;
      if (btn) applyExpectedOutcome(btn);
    });
  });

  function verificationCheckboxes() {
    return Array.prototype.slice.call(document.querySelectorAll(
      "input.use-expected-outcome, input.use-verify-condition"
    ));
  }

  var verifyAllBusy = false;

  function syncVerifyAllSteps() {
    var master = document.querySelector("input.verify-all-steps");
    if (!master || verifyAllBusy) return;
    var boxes = verificationCheckboxes();
    var total = boxes.length;
    var count = 0;
    boxes.forEach(function (box) {
      if (box.checked) count += 1;
    });
    master.disabled = total === 0;
    master.checked = count > 0;
    master.indeterminate = count > 0 && count < total;
  }

  function syncExpectedOutcomeSummary(group, enabled) {
    if (!group) return;
    syncExpectedOutcomeVerifyRow(group, enabled);
    var copyBtn = group.querySelector("button.copy-instruction");
    var saved = copyBtn ? (copyBtn.getAttribute("data-expected-outcome") || "").trim() : "";
    if (copyBtn) copyBtn.setAttribute("data-use-expected-outcome", enabled ? "1" : "0");
    var summaryText = group.querySelector(".instruction-summary-text");
    var expectedEl = group.querySelector(".instruction-expected");
    if (enabled && saved) {
      if (!expectedEl && summaryText) {
        expectedEl = document.createElement("span");
        expectedEl.className = "instruction-expected";
        summaryText.appendChild(expectedEl);
      }
      if (expectedEl) {
        expectedEl.classList.remove("instruction-expected-empty");
        expectedEl.textContent = "預期結果：" + saved;
      }
    } else if (expectedEl) {
      expectedEl.remove();
    }
  }

  Array.prototype.slice.call(document.querySelectorAll("input.use-expected-outcome")).forEach(function (checkbox) {
    checkbox.addEventListener("click", function (event) {
      event.stopPropagation();
    });
    checkbox.addEventListener("change", function (event) {
      event.stopPropagation();
      var group = checkbox.closest(".instruction-group");
      if (!group) return;
      syncExpectedOutcomeVerifyRow(group, checkbox.checked);
      syncVerifyAllSteps();
      var panel = group.querySelector(".expected-outcome");
      var btn = panel ? panel.querySelector("button.apply-expected-outcome") : null;
      if (btn) {
        applyExpectedOutcome(btn, checkbox);
        return;
      }
      applyVerificationToggle(group, checkbox);
    });
  });

  function applyStepFailPolicy(group, changed) {
    var skipBox = group.querySelector("input.skip-on-fail");
    var continueBox = group.querySelector("input.continue-only-on-fail");
    if (!skipBox || !continueBox) return;
    var previousSkip = changed === skipBox ? !skipBox.checked : !!skipBox.checked;
    var previousContinue = changed === continueBox
      ? !continueBox.checked
      : !!continueBox.checked;
    if (changed === skipBox && skipBox.checked) continueBox.checked = false;
    if (changed === continueBox && continueBox.checked) skipBox.checked = false;
    if (window.location.protocol === "file:") {
      skipBox.checked = previousSkip;
      continueBox.checked = previousContinue;
      return;
    }
    var runId = group.getAttribute("data-run-id") || "";
    var eventIndex = group.getAttribute("data-event-index") || "";
    if (!runId || !eventIndex) {
      skipBox.checked = previousSkip;
      continueBox.checked = previousContinue;
      return;
    }
    var skipOnFail = !!skipBox.checked;
    var continueOnlyOnFail = !!continueBox.checked;
    skipBox.disabled = true;
    continueBox.disabled = true;
    fetch("/api/runs/" + encodeURIComponent(runId) + "/events/" + encodeURIComponent(eventIndex) + "/step_fail_policy", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        skip_on_fail: skipOnFail,
        continue_only_on_fail: continueOnlyOnFail
      })
    })
      .then(function (response) { return response.json().then(function (payload) {
        return { ok: response.ok, payload: payload };
      }); })
      .then(function (result) {
        skipBox.disabled = false;
        continueBox.disabled = false;
        if (!result.ok || !result.payload || !result.payload.ok) {
          skipBox.checked = previousSkip;
          continueBox.checked = previousContinue;
          return;
        }
        skipBox.checked = !!result.payload.skip_on_fail;
        continueBox.checked = !!result.payload.continue_only_on_fail;
      })
      .catch(function () {
        skipBox.disabled = false;
        continueBox.disabled = false;
        skipBox.checked = previousSkip;
        continueBox.checked = previousContinue;
      });
  }

  Array.prototype.slice.call(document.querySelectorAll(
    "input.skip-on-fail, input.continue-only-on-fail"
  )).forEach(function (checkbox) {
    checkbox.addEventListener("click", function (event) {
      event.stopPropagation();
    });
    checkbox.addEventListener("change", function (event) {
      event.stopPropagation();
      var group = checkbox.closest(".instruction-group");
      if (!group) return;
      applyStepFailPolicy(group, checkbox);
    });
  });

  function applyVerificationToggle(group, checkbox) {
      if (window.location.protocol === "file:") {
        checkbox.checked = !checkbox.checked;
        syncVerifyAllSteps();
        return;
      }
      var runId = group.getAttribute("data-run-id") || "";
      var eventIndex = group.getAttribute("data-event-index") || "";
      if (!runId || !eventIndex) {
        checkbox.checked = !checkbox.checked;
        syncVerifyAllSteps();
        return;
      }
      var copyBtn = group.querySelector("button.copy-instruction");
      var text = (copyBtn && copyBtn.getAttribute("data-expected-outcome")) || "";
      var enabled = !!checkbox.checked;
      checkbox.disabled = true;
      fetch("/api/runs/" + encodeURIComponent(runId) + "/events/" + encodeURIComponent(eventIndex) + "/expected_outcome", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ expected_outcome: text, use_expected_outcome: enabled })
      })
        .then(function (response) {
          return response.json().then(function (payload) {
            return { ok: response.ok, payload: payload };
          });
        })
        .then(function (result) {
          checkbox.disabled = false;
          if (!result.ok || !result.payload || !result.payload.ok) {
            checkbox.checked = !enabled;
            syncExpectedOutcomeVerifyRow(group, checkbox.checked);
            syncVerifyAllSteps();
            return;
          }
          var saved = result.payload.expected_outcome;
          if (saved == null) saved = "";
          var savedEnabled = !!result.payload.use_expected_outcome;
          checkbox.checked = savedEnabled;
          syncExpectedOutcomeVerifyRow(group, savedEnabled);
          syncVerifyAllSteps();
          if (copyBtn) {
            if (savedEnabled && saved) {
              copyBtn.setAttribute("data-expected-outcome", saved);
              copyBtn.setAttribute("data-use-expected-outcome", "1");
            } else {
              if (!saved) copyBtn.removeAttribute("data-expected-outcome");
              copyBtn.setAttribute("data-use-expected-outcome", savedEnabled ? "1" : "0");
            }
          }
        })
        .catch(function () {
          checkbox.disabled = false;
          checkbox.checked = !enabled;
          syncExpectedOutcomeVerifyRow(group, checkbox.checked);
          syncVerifyAllSteps();
        });
  }

  function setVerifyConditionOff(checkbox, off) {
    var row = checkbox.closest(".verify-condition-row");
    if (row) row.classList.toggle("is-off", !!off);
  }

  function syncExpectedOutcomeVerifyRow(group, enabled) {
    if (!group) return;
    var box = group.querySelector('input.use-verify-condition[data-verify-key="expected_outcome"]');
    if (!box) return;
    box.checked = !!enabled;
    setVerifyConditionOff(box, !enabled);
  }

  function setVerifyConditionsStatus(group, text, isError) {
    var status = group.querySelector(".verify-conditions-status");
    if (!status) return;
    status.textContent = text || "";
    if (isError) status.classList.add("error");
    else status.classList.remove("error");
  }

  function verifyConditionSelector(checkbox) {
    var key = checkbox.getAttribute("data-verify-key") || "";
    if (!key || key === "expected_outcome") return "";
    var index = checkbox.getAttribute("data-verify-index");
    if (index == null || index === "") return key;
    return key + ":" + index;
  }

  function collectDisabledVerifyConditions(group) {
    var disabled = [];
    Array.prototype.slice.call(group.querySelectorAll("input.use-verify-condition")).forEach(function (box) {
      if (box.checked) return;
      var selector = verifyConditionSelector(box);
      if (selector) disabled.push(selector);
    });
    return disabled;
  }

  function setWindowVerifyBusy(group, busy) {
    Array.prototype.slice.call(group.querySelectorAll("input.use-verify-condition")).forEach(function (box) {
      if (box.getAttribute("data-verify-key") === "expected_outcome") return;
      box.disabled = !!busy;
    });
  }

  function applyVerifyConditions(group, checkbox) {
    var previous = !checkbox.checked;
    if (window.location.protocol === "file:") {
      checkbox.checked = previous;
      setVerifyConditionOff(checkbox, !checkbox.checked);
      setVerifyConditionsStatus(group, "請透過主程式開啟報告以修改驗證條件。", true);
      syncVerifyAllSteps();
      return;
    }
    var runId = group.getAttribute("data-run-id") || "";
    var eventIndex = group.getAttribute("data-event-index") || "";
    if (!runId || !eventIndex) {
      checkbox.checked = previous;
      setVerifyConditionOff(checkbox, !checkbox.checked);
      setVerifyConditionsStatus(group, "缺少事件資訊。", true);
      syncVerifyAllSteps();
      return;
    }
    var disabled = collectDisabledVerifyConditions(group);
    setWindowVerifyBusy(group, true);
    setVerifyConditionsStatus(group, "儲存中…", false);
    fetch("/api/runs/" + encodeURIComponent(runId) + "/events/" + encodeURIComponent(eventIndex) + "/verify_conditions", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ disabled: disabled })
    })
      .then(function (response) {
        return response.json().then(function (payload) {
          return { ok: response.ok, payload: payload };
        });
      })
      .then(function (result) {
        setWindowVerifyBusy(group, false);
        if (!result.ok || !result.payload || !result.payload.ok) {
          checkbox.checked = previous;
          setVerifyConditionOff(checkbox, !checkbox.checked);
          var err = (result.payload && result.payload.error) || "儲存失敗";
          setVerifyConditionsStatus(group, err, true);
          syncVerifyAllSteps();
          return;
        }
        var saved = result.payload.disabled;
        if (!Array.isArray(saved)) saved = [];
        var savedSet = {};
        saved.forEach(function (selector) { savedSet[selector] = true; });
        Array.prototype.slice.call(group.querySelectorAll("input.use-verify-condition")).forEach(function (box) {
          var selector = verifyConditionSelector(box);
          if (!selector) return;
          var on = !savedSet[selector];
          box.checked = on;
          setVerifyConditionOff(box, !on);
        });
        syncVerifyAllSteps();
        setVerifyConditionsStatus(group, "已儲存", false);
        window.setTimeout(function () {
          var status = group.querySelector(".verify-conditions-status");
          if (status && status.textContent === "已儲存") status.textContent = "";
        }, 1200);
      })
      .catch(function () {
        setWindowVerifyBusy(group, false);
        checkbox.checked = previous;
        setVerifyConditionOff(checkbox, !checkbox.checked);
        setVerifyConditionsStatus(group, "無法連線主程式，請確認主程式正在執行。", true);
        syncVerifyAllSteps();
      });
  }

  Array.prototype.slice.call(document.querySelectorAll("input.use-verify-condition")).forEach(function (checkbox) {
    checkbox.addEventListener("click", function (event) {
      event.stopPropagation();
    });
    checkbox.addEventListener("change", function (event) {
      event.stopPropagation();
      var group = checkbox.closest(".instruction-group");
      if (!group) return;
      setVerifyConditionOff(checkbox, !checkbox.checked);
      if (checkbox.getAttribute("data-verify-key") === "expected_outcome") {
        var summaryBox = group.querySelector(".verify-step input.use-expected-outcome");
        if (summaryBox) summaryBox.checked = checkbox.checked;
        syncVerifyAllSteps();
        var outcomePanel = group.querySelector(".expected-outcome");
        var outcomeBtn = outcomePanel ? outcomePanel.querySelector("button.apply-expected-outcome") : null;
        if (outcomeBtn) {
          applyExpectedOutcome(outcomeBtn, checkbox);
          return;
        }
        if (summaryBox) applyVerificationToggle(group, summaryBox);
        else applyVerificationToggle(group, checkbox);
        return;
      }
      syncVerifyAllSteps();
      applyVerifyConditions(group, checkbox);
    });
  });

  (function initVerifyAll() {
    var master = document.querySelector("input.verify-all-steps");
    if (!master) return;

    function restoreBoxes(boxes, previous) {
      boxes.forEach(function (box, index) {
        box.checked = previous[index];
        box.disabled = false;
        setVerifyConditionOff(box, !box.checked);
      });
      Array.prototype.slice.call(document.querySelectorAll(".instruction-group")).forEach(function (group) {
        var summary = group.querySelector("input.use-expected-outcome");
        syncExpectedOutcomeSummary(group, summary ? summary.checked : false);
      });
    }

    master.addEventListener("change", function () {
      var enabled = !!master.checked;
      master.indeterminate = false;
      if (window.location.protocol === "file:") {
        syncVerifyAllSteps();
        window.alert("請透過主程式開啟報告以修改驗證條件。");
        return;
      }
      var runId = toolbarRunId();
      if (!runId) {
        syncVerifyAllSteps();
        window.alert("缺少事件資訊。");
        return;
      }
      var boxes = verificationCheckboxes();
      var previous = boxes.map(function (box) { return box.checked; });
      verifyAllBusy = true;
      master.disabled = true;
      boxes.forEach(function (box) {
        box.checked = enabled;
        box.disabled = true;
        setVerifyConditionOff(box, !enabled);
      });
      Array.prototype.slice.call(document.querySelectorAll(".instruction-group")).forEach(function (group) {
        syncExpectedOutcomeSummary(group, enabled);
      });
      fetch("/api/runs/" + encodeURIComponent(runId) + "/verifications", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ enabled: enabled })
      })
        .then(function (response) {
          return response.json().then(function (payload) {
            return { ok: response.ok, payload: payload };
          });
        })
        .then(function (result) {
          verifyAllBusy = false;
          if (!result.ok || !result.payload || !result.payload.ok) {
            restoreBoxes(boxes, previous);
            syncVerifyAllSteps();
            var err = (result.payload && result.payload.error) || "儲存失敗";
            window.alert(err);
            return;
          }
          var savedEnabled = !!result.payload.enabled;
          boxes.forEach(function (box) {
            box.checked = savedEnabled;
            box.disabled = false;
            setVerifyConditionOff(box, !savedEnabled);
          });
          Array.prototype.slice.call(document.querySelectorAll(".instruction-group")).forEach(function (group) {
            syncExpectedOutcomeSummary(group, savedEnabled);
          });
          syncVerifyAllSteps();
        })
        .catch(function () {
          verifyAllBusy = false;
          restoreBoxes(boxes, previous);
          syncVerifyAllSteps();
          window.alert("無法連線主程式，請確認主程式正在執行。");
        });
    });

    syncVerifyAllSteps();
  })();

  function applyExpectedOutcome(btn, revertCheckbox) {
      var panel = btn.closest(".expected-outcome");
      var group = btn.closest(".instruction-group");
      function revertExpectedToggle() {
        if (!revertCheckbox || !group) return;
        revertCheckbox.checked = !revertCheckbox.checked;
        var summary = group.querySelector(".verify-step input.use-expected-outcome");
        if (summary && summary !== revertCheckbox) summary.checked = revertCheckbox.checked;
        syncExpectedOutcomeVerifyRow(group, summary ? summary.checked : revertCheckbox.checked);
        syncVerifyAllSteps();
      }
      if (!panel || !group) {
        revertExpectedToggle();
        return;
      }
      var input = panel.querySelector(".expected-outcome-input");
      var checkbox = group.querySelector("input.use-expected-outcome");
      if (!input) {
        revertExpectedToggle();
        return;
      }
      if (window.location.protocol === "file:") {
        revertExpectedToggle();
        setExpectedOutcomeStatus(panel, "請透過主程式開啟報告以修改預期結果。", true);
        return;
      }
      var runId = group.getAttribute("data-run-id") || "";
      var eventIndex = group.getAttribute("data-event-index") || "";
      if (!runId || !eventIndex) {
        revertExpectedToggle();
        setExpectedOutcomeStatus(panel, "缺少事件資訊。", true);
        return;
      }
      var text = input.value || "";
      var enabled = checkbox ? !!checkbox.checked : false;
      var outcomeBox = group.querySelector('input.use-verify-condition[data-verify-key="expected_outcome"]');
      btn.disabled = true;
      if (checkbox) checkbox.disabled = true;
      if (outcomeBox) outcomeBox.disabled = true;
      setExpectedOutcomeStatus(panel, "套用中…", false);
      fetch("/api/runs/" + encodeURIComponent(runId) + "/events/" + encodeURIComponent(eventIndex) + "/expected_outcome", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ expected_outcome: text, use_expected_outcome: enabled })
      })
        .then(function (response) {
          return response.json().then(function (payload) {
            return { ok: response.ok, payload: payload };
          });
        })
        .then(function (result) {
          btn.disabled = false;
          if (checkbox) checkbox.disabled = false;
          if (outcomeBox) outcomeBox.disabled = false;
          if (!result.ok || !result.payload || !result.payload.ok) {
            revertExpectedToggle();
            var err = (result.payload && result.payload.error) || "套用失敗";
            setExpectedOutcomeStatus(panel, err, true);
            return;
          }
          var saved = result.payload.expected_outcome;
          if (saved == null) saved = "";
          input.value = saved;
          var enabled = !!result.payload.use_expected_outcome;
          if (checkbox) checkbox.checked = enabled;
          syncExpectedOutcomeVerifyRow(group, enabled);
          var copyBtn = group.querySelector("button.copy-instruction");
          if (copyBtn) {
            if (enabled && saved) {
              copyBtn.setAttribute("data-expected-outcome", saved);
              copyBtn.setAttribute("data-use-expected-outcome", "1");
            } else {
              if (!saved) copyBtn.removeAttribute("data-expected-outcome");
              copyBtn.setAttribute("data-use-expected-outcome", enabled ? "1" : "0");
            }
          }
          var summaryText = group.querySelector(".instruction-summary-text");
          var expectedEl = group.querySelector(".instruction-expected");
          if (enabled && saved) {
            if (!expectedEl && summaryText) {
              expectedEl = document.createElement("span");
              expectedEl.className = "instruction-expected";
              summaryText.appendChild(expectedEl);
            }
            if (expectedEl) {
              expectedEl.classList.remove("instruction-expected-empty");
              expectedEl.textContent = "預期結果：" + saved;
            }
          } else if (expectedEl) {
            expectedEl.remove();
          }
          syncVerifyAllSteps();
          btn.classList.add("applied");
          setExpectedOutcomeStatus(panel, "已套用", false);
          window.setTimeout(function () {
            btn.classList.remove("applied");
          }, 1200);
        })
        .catch(function () {
          btn.disabled = false;
          if (checkbox) checkbox.disabled = false;
          if (outcomeBox) outcomeBox.disabled = false;
          revertExpectedToggle();
          setExpectedOutcomeStatus(panel, "無法連線主程式，請確認主程式正在執行。", true);
        });
  }

  function setStepInstructionStatus(panel, text, isError) {
    var status = panel.querySelector(".step-instruction-status");
    if (!status) return;
    status.textContent = text || "";
    if (isError) status.classList.add("error");
    else status.classList.remove("error");
  }

  Array.prototype.slice.call(document.querySelectorAll("button.apply-step-instruction")).forEach(function (btn) {
    btn.addEventListener("click", function (event) {
      event.preventDefault();
      event.stopPropagation();
      applyStepInstruction(btn);
    });
  });

  Array.prototype.slice.call(document.querySelectorAll(".step-instruction-input")).forEach(function (input) {
    input.addEventListener("keydown", function (event) {
      if (!(event.key === "Enter" && (event.ctrlKey || event.metaKey))) return;
      event.preventDefault();
      event.stopPropagation();
      var panel = input.closest(".step-instruction");
      var btn = panel ? panel.querySelector("button.apply-step-instruction") : null;
      if (btn) applyStepInstruction(btn);
    });
  });

  function applyStepInstruction(btn) {
      var panel = btn.closest(".step-instruction");
      var group = btn.closest(".instruction-group");
      if (!panel || !group) return;
      var input = panel.querySelector(".step-instruction-input");
      if (!input) return;
      if (window.location.protocol === "file:") {
        setStepInstructionStatus(panel, "請透過主程式開啟報告以修改指令。", true);
        return;
      }
      var runId = group.getAttribute("data-run-id") || "";
      var eventIndex = group.getAttribute("data-event-index") || "";
      if (!runId || !eventIndex) {
        setStepInstructionStatus(panel, "缺少事件資訊。", true);
        return;
      }
      var text = input.value || "";
      btn.disabled = true;
      setStepInstructionStatus(panel, "套用中…", false);
      fetch("/api/runs/" + encodeURIComponent(runId) + "/events/" + encodeURIComponent(eventIndex) + "/instruction", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ instruction: text })
      })
        .then(function (response) {
          return response.json().then(function (payload) {
            return { ok: response.ok, payload: payload };
          });
        })
        .then(function (result) {
          btn.disabled = false;
          if (!result.ok || !result.payload || !result.payload.ok) {
            var err = (result.payload && result.payload.error) || "套用失敗";
            setStepInstructionStatus(panel, err, true);
            return;
          }
          var saved = result.payload.instruction || "";
          input.value = saved;
          var title = group.querySelector(".instruction-title");
          if (title && saved) title.textContent = saved;
          var copyBtn = group.querySelector("button.copy-instruction");
          if (copyBtn && saved) copyBtn.setAttribute("data-instruction", saved);
          var charBox = group.querySelector("input.use-char-target");
          if (charBox && Object.prototype.hasOwnProperty.call(result.payload, "use_char_target")) {
            charBox.checked = !!result.payload.use_char_target;
          }
          btn.classList.add("applied");
          setStepInstructionStatus(panel, "已套用", false);
          window.setTimeout(function () {
            btn.classList.remove("applied");
          }, 1200);
        })
        .catch(function () {
          btn.disabled = false;
          setStepInstructionStatus(panel, "無法連線主程式，請確認主程式正在執行。", true);
        });
  }

  function setCharTargetStatus(panel, text, isError) {
    var status = panel.querySelector(".char-target-status");
    if (!status) return;
    status.textContent = text || "";
    if (isError) status.classList.add("error");
    else status.classList.remove("error");
  }

  function applyCharTarget(btn) {
      var panel = btn.closest(".char-target");
      var group = btn.closest(".instruction-group");
      if (!panel || !group) return;
      var checkbox = panel.querySelector("input.use-char-target");
      if (!checkbox) return;
      if (window.location.protocol === "file:") {
        setCharTargetStatus(panel, "請透過主程式開啟報告以修改點擊字元。", true);
        return;
      }
      var runId = group.getAttribute("data-run-id") || "";
      var eventIndex = group.getAttribute("data-event-index") || "";
      if (!runId || !eventIndex) {
        setCharTargetStatus(panel, "缺少事件資訊。", true);
        return;
      }
      btn.disabled = true;
      setCharTargetStatus(panel, "套用中…", false);
      fetch("/api/runs/" + encodeURIComponent(runId) + "/events/" + encodeURIComponent(eventIndex) + "/char_target", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ use_char_target: !!checkbox.checked })
      })
        .then(function (response) {
          return response.json().then(function (payload) {
            return { ok: response.ok, payload: payload };
          });
        })
        .then(function (result) {
          btn.disabled = false;
          if (!result.ok || !result.payload || !result.payload.ok) {
            var err = (result.payload && result.payload.error) || "套用失敗";
            setCharTargetStatus(panel, err, true);
            return;
          }
          var instruction = result.payload.instruction || "";
          if (Object.prototype.hasOwnProperty.call(result.payload, "use_char_target")) {
            checkbox.checked = !!result.payload.use_char_target;
          }
          var title = group.querySelector(".instruction-title");
          if (title && instruction) title.textContent = instruction;
          var copyBtn = group.querySelector("button.copy-instruction");
          if (copyBtn && instruction) copyBtn.setAttribute("data-instruction", instruction);
          var instructionInput = group.querySelector(".step-instruction-input");
          if (instructionInput && instruction) instructionInput.value = instruction;
          btn.classList.add("applied");
          setCharTargetStatus(panel, "已套用", false);
          window.setTimeout(function () {
            btn.classList.remove("applied");
          }, 1200);
        })
        .catch(function () {
          btn.disabled = false;
          setCharTargetStatus(panel, "無法連線主程式，請確認主程式正在執行。", true);
        });
  }

  Array.prototype.slice.call(document.querySelectorAll("button.apply-char-target")).forEach(function (btn) {
    btn.addEventListener("click", function (event) {
      event.preventDefault();
      event.stopPropagation();
      applyCharTarget(btn);
    });
  });

  var addDialog = document.getElementById("add-step-dialog");
  var addForm = addDialog ? addDialog.querySelector("form") : null;
  var addStatus = addDialog ? addDialog.querySelector(".add-step-status") : null;
  var instructionDirty = false;

  function toolbarRunId() {
    var toolbar = document.querySelector(".recording-toolbar");
    return toolbar ? (toolbar.getAttribute("data-run-id") || "") : "";
  }

  function setAddStatus(text, isError) {
    if (!addStatus) return;
    addStatus.textContent = text || "";
    if (isError) addStatus.classList.add("error");
    else addStatus.classList.remove("error");
  }

  function fieldForKind(kind) {
    return addForm ? addForm.querySelector('[data-kind-field="' + kind + '"]') : null;
  }

  function suggestedInstruction(kind) {
    if (!addForm) return "";
    if (kind === "text_input") {
      var text = ((addForm.querySelector('[name="text"]') || {}).value || "").trim();
      return text ? ("輸入「" + text + "」") : "";
    }
    if (kind === "key_press") {
      var key = ((addForm.querySelector('[name="key"]') || {}).value || "").trim();
      return key ? ("按下 " + key + " 鍵") : "";
    }
    if (kind === "hotkey") {
      var combo = ((addForm.querySelector('[name="keys"]') || {}).value || "").trim();
      return combo ? ("按下 " + combo) : "";
    }
    if (kind === "scroll") {
      var delta = ((addForm.querySelector('[name="scroll_delta"]') || {}).value || "");
      if (delta === "1") return "向上捲動";
      if (delta === "-1") return "向下捲動";
      return "";
    }
    if (kind === "wait") {
      var seconds = ((addForm.querySelector('[name="duration_seconds"]') || {}).value || "").trim();
      return seconds ? ("等待 " + seconds + " 秒") : "";
    }
    if (kind === "condition") {
      var presence = ((addForm.querySelector('[name="presence"]') || {}).value || "has");
      var target = ((addForm.querySelector('[name="condition_target"]') || {}).value || "").trim();
      var thenAction = ((addForm.querySelector('[name="then_action"]') || {}).value || "").trim();
      if (!target) return "";
      var prefix = presence === "missing" ? "如果畫面上沒有" : "如果畫面上有";
      return thenAction ? (prefix + target + "，則" + thenAction) : (prefix + target);
    }
    return "";
  }

  function syncKindFields() {
    if (!addForm) return;
    var kind = (addForm.querySelector('[name="kind"]') || {}).value || "click";
    Array.prototype.slice.call(addForm.querySelectorAll("[data-kind-field]")).forEach(function (row) {
      var match = row.getAttribute("data-kind-field") === kind;
      row.hidden = !match;
      Array.prototype.slice.call(row.querySelectorAll("input, select, textarea")).forEach(function (el) {
        el.disabled = !match;
      });
    });
    if (!instructionDirty) {
      var instruction = addForm.querySelector('[name="instruction"]');
      if (instruction) instruction.value = suggestedInstruction(kind);
    }
  }

  function closeAddDialog() {
    if (!addDialog) return;
    addDialog.classList.remove("open");
    addDialog.setAttribute("hidden", "");
    setAddStatus("", false);
  }

  function openAddDialog(afterEventIndex, runId) {
    if (!addDialog || !addForm) return;
    if (window.location.protocol === "file:") {
      window.alert("無法新增：請從主程式的「報告列表」開啟此頁（需本機服務）。");
      return;
    }
    addForm.reset();
    instructionDirty = false;
    addForm.setAttribute("data-after-event-index", afterEventIndex == null ? "" : String(afterEventIndex));
    addForm.setAttribute("data-run-id", runId || toolbarRunId() || "");
    var kindSelect = addForm.querySelector('[name="kind"]');
    if (kindSelect) kindSelect.value = "click";
    syncKindFields();
    setAddStatus("", false);
    addDialog.removeAttribute("hidden");
    addDialog.classList.add("open");
    var first = addForm.querySelector('[name="kind"]');
    if (first && typeof first.focus === "function") first.focus();
  }

  Array.prototype.slice.call(document.querySelectorAll("button.add-instruction")).forEach(function (btn) {
    btn.addEventListener("click", function (event) {
      event.preventDefault();
      event.stopPropagation();
      var group = btn.closest(".instruction-group");
      var eventIndex = group ? group.getAttribute("data-event-index") : "";
      var parsed = eventIndex ? parseInt(eventIndex, 10) : NaN;
      var runId = group ? (group.getAttribute("data-run-id") || "") : "";
      openAddDialog(Number.isFinite(parsed) ? parsed : null, runId);
    });
  });

  Array.prototype.slice.call(document.querySelectorAll("button.add-wait-instruction")).forEach(function (btn) {
    btn.addEventListener("click", function (event) {
      event.preventDefault();
      event.stopPropagation();
      if (window.location.protocol === "file:") {
        window.alert("無法新增：請從主程式的「報告列表」開啟此頁（需本機服務）。");
        return;
      }
      var group = btn.closest(".instruction-group");
      var runId = (group && group.getAttribute("data-run-id")) || toolbarRunId();
      var afterRaw = btn.getAttribute("data-after-event-index") || "";
      var durationRaw = btn.getAttribute("data-duration-seconds") || "";
      var afterIndex = parseInt(afterRaw, 10);
      var duration = Number(durationRaw);
      if (!runId || !Number.isFinite(afterIndex) || !(duration > 0)) {
        window.alert("缺少等待資訊。");
        return;
      }
      var seconds = Math.ceil(duration);
      if (!window.confirm("確定在此步驟後加入等待 " + seconds + " 秒？")) return;
      btn.disabled = true;
      fetch("/api/runs/" + encodeURIComponent(runId) + "/events/add", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          kind: "wait",
          after_event_index: afterIndex,
          duration_seconds: seconds
        })
      })
        .then(function (response) {
          return response.json().then(function (payload) {
            return { ok: response.ok, payload: payload };
          });
        })
        .then(function (result) {
          if (!result.ok || !result.payload || !result.payload.ok) {
            btn.disabled = false;
            var err = (result.payload && result.payload.error) || "新增失敗";
            window.alert(err);
            return;
          }
          var newIndex = result.payload.event_index;
          var hash = newIndex ? ("#event-" + newIndex) : "";
          window.location.hash = hash;
          window.location.reload();
        })
        .catch(function () {
          btn.disabled = false;
          window.alert("無法連線主程式，請確認主程式正在執行。");
        });
    });
  });

  var addToolbar = document.querySelector("button.add-recording-step");
  if (addToolbar) {
    addToolbar.addEventListener("click", function (event) {
      event.preventDefault();
      openAddDialog(null, toolbarRunId());
    });
  }

  if (addDialog) {
    addDialog.addEventListener("click", function (event) {
      if (event.target === addDialog) closeAddDialog();
    });
  }
  document.addEventListener("keydown", function (event) {
    if (event.key === "Escape" && addDialog && addDialog.classList.contains("open")) {
      closeAddDialog();
    }
  });
  if (addForm) {
    var kindSelect = addForm.querySelector('[name="kind"]');
    if (kindSelect) {
      kindSelect.addEventListener("change", function () {
        instructionDirty = false;
        syncKindFields();
      });
    }
    var instructionInput = addForm.querySelector('[name="instruction"]');
    if (instructionInput) {
      instructionInput.addEventListener("input", function () {
        instructionDirty = true;
      });
    }
    Array.prototype.slice.call(addForm.querySelectorAll("[data-kind-field] input, [data-kind-field] select")).forEach(function (el) {
      el.addEventListener("input", function () {
        if (!instructionDirty) syncKindFields();
      });
      el.addEventListener("change", function () {
        if (!instructionDirty) syncKindFields();
      });
    });
    var cancelBtn = addForm.querySelector("button.add-step-cancel");
    if (cancelBtn) {
      cancelBtn.addEventListener("click", function (event) {
        event.preventDefault();
        closeAddDialog();
      });
    }
    addForm.addEventListener("submit", function (event) {
      event.preventDefault();
      var runId = addForm.getAttribute("data-run-id") || toolbarRunId();
      if (!runId) {
        setAddStatus("缺少錄製資訊。", true);
        return;
      }
      var kind = (addForm.querySelector('[name="kind"]') || {}).value || "";
      var instruction = ((addForm.querySelector('[name="instruction"]') || {}).value || "").trim();
      var expectedOutcome = ((addForm.querySelector('[name="expected_outcome"]') || {}).value || "");
      var afterRaw = addForm.getAttribute("data-after-event-index") || "";
      var body = { kind: kind, instruction: instruction, expected_outcome: expectedOutcome };
      if (afterRaw !== "") {
        var afterIndex = parseInt(afterRaw, 10);
        if (Number.isFinite(afterIndex)) body.after_event_index = afterIndex;
      }
      if (kind === "text_input") {
        body.text = ((addForm.querySelector('[name="text"]') || {}).value || "");
      } else if (kind === "key_press") {
        body.key = ((addForm.querySelector('[name="key"]') || {}).value || "");
      } else if (kind === "hotkey") {
        body.keys = ((addForm.querySelector('[name="keys"]') || {}).value || "");
      } else if (kind === "scroll") {
        var scrollRaw = ((addForm.querySelector('[name="scroll_delta"]') || {}).value || "");
        body.scroll_delta = parseInt(scrollRaw, 10);
      } else if (kind === "wait") {
        var durationRaw = ((addForm.querySelector('[name="duration_seconds"]') || {}).value || "");
        body.duration_seconds = Number(durationRaw);
      } else if (kind === "condition") {
        body.presence = ((addForm.querySelector('[name="presence"]') || {}).value || "has");
        body.text = ((addForm.querySelector('[name="condition_target"]') || {}).value || "");
        body.then_action = ((addForm.querySelector('[name="then_action"]') || {}).value || "");
      }
      var submitBtn = addForm.querySelector("button.add-step-submit");
      if (submitBtn) submitBtn.disabled = true;
      setAddStatus("新增中…", false);
      fetch("/api/runs/" + encodeURIComponent(runId) + "/events/add", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body)
      })
        .then(function (response) {
          return response.json().then(function (payload) {
            return { ok: response.ok, payload: payload };
          });
        })
        .then(function (result) {
          if (submitBtn) submitBtn.disabled = false;
          if (!result.ok || !result.payload || !result.payload.ok) {
            var err = (result.payload && result.payload.error) || "新增失敗";
            setAddStatus(err, true);
            return;
          }
          var newIndex = result.payload.event_index;
          var hash = newIndex ? ("#event-" + newIndex) : "";
          window.location.hash = hash;
          window.location.reload();
        })
        .catch(function () {
          if (submitBtn) submitBtn.disabled = false;
          setAddStatus("無法連線主程式，請確認主程式正在執行。", true);
        });
    });
  }

  (function openHashedEvent() {
    var hash = window.location.hash || "";
    var match = hash.match(/^#event-(\\d+)$/);
    if (!match) return;
    var group = document.getElementById("event-" + match[1]);
    if (!group) {
      group = document.querySelector(
        '.instruction-group[data-event-index="' + match[1] + '"]'
      );
    }
    if (!group) return;
    group.open = true;
    if (typeof group.scrollIntoView === "function") {
      group.scrollIntoView({ block: "start" });
    }
  })();
})();
""".strip()
