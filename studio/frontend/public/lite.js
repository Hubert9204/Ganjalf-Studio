// SPDX-License-Identifier: AGPL-3.0-only
// Ganjalf: what the agents are doing and what they need, for the browser of a TV or an old device.
// Follow work, read results, answer approvals, stop a reply. ES5 and XMLHttpRequest on purpose, and
// text is only ever set as text. The server decides what the account may see, as for every page.
(function () {
  "use strict";

  var IT = {
    signIn: "Accedi", user: "Nome utente", password: "Password", wrong: "Nome utente o password non corretti",
    tries: "Troppi tentativi: riprova tra poco", change: "Prima imposta la password nell'interfaccia completa, su un altro dispositivo.",
    waiting: "In attesa di te", mayUse: "L'agente può usare {0}?", allow: "Consenti", deny: "Non consentire",
    tooLong: "La richiesta è troppo lunga per questa vista: aprila nell'interfaccia completa.",
    running: "In corso", nothing: "Nessun lavoro in corso", plans: "Piani", chats: "Chat recenti", none: "Niente da mostrare",
    back: "Indietro", stop: "Ferma", out: "Esci", whole: "Interfaccia completa", tasks: "{0} attività su {1}",
    live: "Aggiornato in tempo reale", lost: "Connessione interrotta, riprovo…", failed: "Operazione non riuscita",
    you: "Tu", used: "Ha usato: {0}", untitled: "Senza titolo", report: "Risultato", writing: "Sta scrivendo…", device: "Dispositivi",
    online: "collegato", offline: "non collegato",
    status: { running: "in corso", completed: "completato", failed: "non riuscito", cancelled: "annullato", interrupted: "interrotto", pending: "da fare", in_progress: "in corso", blocked: "non completato" }
  };
  var EN = {
    signIn: "Sign in", user: "User name", password: "Password", wrong: "Wrong user name or password",
    tries: "Too many tries: wait a moment", change: "First set the password in the whole interface, on another device.",
    waiting: "Waiting for you", mayUse: "May the agent use {0}?", allow: "Allow", deny: "Do not allow",
    tooLong: "The request is too long for this view: open it in the whole interface.",
    running: "In progress", nothing: "Nothing is running", plans: "Plans", chats: "Recent chats", none: "Nothing to show",
    back: "Back", stop: "Stop", out: "Sign out", whole: "Whole interface", tasks: "{0} of {1} tasks",
    live: "Updated in real time", lost: "Connection lost, trying again…", failed: "That did not work",
    you: "You", used: "Used: {0}", untitled: "Untitled", report: "Result", writing: "Writing…", device: "Devices",
    online: "connected", offline: "not connected",
    status: { running: "in progress", completed: "completed", failed: "not completed", cancelled: "cancelled", interrupted: "interrupted", pending: "to do", in_progress: "in progress", blocked: "not completed" }
  };
  var T = /^it/i.test(navigator.language || "") ? IT : EN;
  if (T === IT) document.documentElement.lang = "it";

  var page = document.getElementById("page");
  var state = document.getElementById("state");
  var view = { name: "home" };
  var topics = "";
  var turn = 0; // of the session: an answer for an earlier one is dropped
  var memory = {};

  function keep(name, value) {
    memory[name] = value;
    try {
      if (value === null) localStorage.removeItem("ganjalf_lite_" + name);
      else localStorage.setItem("ganjalf_lite_" + name, value);
    } catch (error) { /* kept for this visit only */ }
  }
  function kept(name) {
    if (memory[name] !== undefined) return memory[name];
    try { return localStorage.getItem("ganjalf_lite_" + name); } catch (error) { return null; }
  }
  function say(text) {
    for (var i = 1; i < arguments.length; i++) text = text.replace("{" + (i - 1) + "}", arguments[i]);
    return text;
  }

  // --- the server ----------------------------------------------------------------------------------

  function send(method, path, body, done, wait) {
    var request = new XMLHttpRequest();
    request.open(method, path, true);
    request.timeout = wait || 20000;
    var token = kept("token");
    if (token) request.setRequestHeader("Authorization", "Bearer " + token);
    if (body) request.setRequestHeader("Content-Type", "application/json");
    var over = false;
    function end(status) {
      if (over) return;
      over = true;
      var data = null;
      try { data = JSON.parse(request.responseText); } catch (error) { /* not for us */ }
      done(status, data);
    }
    request.onload = function () { end(request.status); };
    request.onerror = request.ontimeout = function () { end(0); };
    request.send(body ? JSON.stringify(body) : null);
  }

  var renewing = null;
  function renew(then) {
    if (renewing) { renewing.push(then); return; }
    renewing = [then];
    send("POST", "/api/auth/refresh", { refresh_token: kept("refresh") || "" }, function (status, data) {
      if (status === 200 && data) { keep("token", data.access_token); keep("refresh", data.refresh_token); }
      var all = renewing;
      renewing = null;
      for (var i = 0; i < all.length; i++) all[i](status);
    });
  }

  /** With one new try when the sign-in ran out; `done(status, data)`, 0 when there was no answer. */
  function call(method, path, body, done, wait) {
    var mine = turn;
    function answer(status, data) { if (mine === turn) done(status, data); }
    send(method, path, body, function (status, data) {
      if (status !== 401) { answer(status, data); return; }
      renew(function (renewed) {
        if (mine !== turn) return;
        if (renewed === 200) send(method, path, body, answer, wait);
        else if (renewed === 401 || renewed === 422) signOut();
        else answer(0, null);
      });
    }, wait);
  }

  // --- building the page -----------------------------------------------------------------------------

  function make(tag, className, text) {
    var node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined && text !== null) node.appendChild(document.createTextNode(String(text)));
    return node;
  }
  function button(className, text, action, key) {
    var node = make("button", className, text);
    node.type = "button";
    if (key) node.setAttribute("data-key", key);
    node.onclick = action;
    return node;
  }
  function row(title, note, tone, action, key) {
    var node = button("row", null, action, key);
    node.appendChild(make("span", "title", title));
    if (note) node.appendChild(make("span", "note " + (tone || ""), note));
    return node;
  }

  /** Puts the new page in place of the old one, with the focus and the scroll where they were. */
  function show(parts) {
    var focused = document.activeElement && document.activeElement.getAttribute("data-key");
    var at = window.pageYOffset;
    while (page.firstChild) page.removeChild(page.firstChild);
    for (var i = 0; i < parts.length; i++) page.appendChild(parts[i]);
    var all = page.querySelectorAll("[data-key]");
    var next = null;
    for (var j = 0; j < all.length; j++) if (all[j].getAttribute("data-key") === focused) next = all[j];
    if (next || all[0]) (next || all[0]).focus();
    window.scrollTo(0, next ? at : 0);
  }

  // --- sign in -------------------------------------------------------------------------------------

  function signOut() {
    turn++;
    keep("token", null);
    keep("refresh", null);
    topics = "";
    signIn("");
  }

  function signIn(problem) {
    view = { name: "signIn" };
    state.textContent = "";
    send("GET", "/api/auth/status", null, function (status, about) {
      var several = !about || about.login_mode === "multi";
      var form = make("form");
      form.appendChild(make("h1", "", T.signIn));
      var user = make("input");
      user.type = "text"; user.name = "username"; user.autocomplete = "username"; user.id = "user";
      user.value = several ? "" : about.default_username;
      if (several) {
        var first = make("label", "", T.user); first.htmlFor = "user";
        form.appendChild(first); form.appendChild(user);
      }
      var second = make("label", "", T.password); second.htmlFor = "password";
      var password = make("input");
      password.type = "password"; password.autocomplete = "current-password"; password.id = "password";
      form.appendChild(second); form.appendChild(password);
      var note = make("p", "bad", problem); note.setAttribute("role", "alert");
      form.appendChild(note);
      var go = make("button", "main short", T.signIn); go.type = "submit";
      form.appendChild(go);
      form.onsubmit = function (event) {
        event.preventDefault();
        go.disabled = true;
        send("POST", "/api/auth/login", { username: user.value, password: password.value }, function (code, data) {
          go.disabled = false;
          if (code === 200 && data && !data.must_change_password) {
            keep("token", data.access_token); keep("refresh", data.refresh_token);
            turn++;
            open({ name: "home" });
            listen(turn);
          } else {
            note.textContent = code === 200 ? T.change : code === 401 ? T.wrong : code === 429 ? T.tries : T.failed;
            password.value = ""; password.focus();
          }
        });
      };
      show([form]);
      (several ? user : password).focus();
    });
  }

  // --- what there is to see ------------------------------------------------------------------------

  function open(next) {
    if (view.live && view.live.request) view.live.request.abort();
    view = next;
    window.scrollTo(0, 0);
    draw();
  }

  function draw() {
    if (view.name === "home") home();
    else if (view.name === "chat") chat(view.id);
    else if (view.name === "plan") plan(view.id);
  }

  function tone(status) {
    return status === "completed" ? "good" : status === "running" || status === "in_progress" ? "wait" : status === "pending" ? "" : "bad";
  }

  function act(method, path, body) {
    return function () {
      this.disabled = true;
      call(method, path, body, function (status) {
        // 404: answered on another device, or over by now.
        if (status !== 200 && status !== 404) state.textContent = T.failed;
        draw();
      });
    };
  }

  function readable(text) {
    var value;
    try { value = JSON.parse(text); } catch (error) { return text; }
    if (!value || typeof value !== "object") return text;
    var lines = [];
    for (var name in value) lines.push(name + ": " + (typeof value[name] === "string" ? value[name] : JSON.stringify(value[name])));
    return lines.join("\n");
  }

  function approval(item) {
    var box = make("div", "ask");
    box.appendChild(make("p", "title", say(T.mayUse, item.tool || "skill")));
    var answer = function (decision) {
      return act("POST", "/api/inference/tool-confirm", { session_id: item.sessionId, approval_id: item.approvalId, decision: decision });
    };
    if (item.complete) {
      box.appendChild(make("pre", "", readable(item.arguments)));
      box.appendChild(button("main short", T.allow, answer("allow"), "allow-" + item.approvalId));
    } else box.appendChild(make("p", "note", T.tooLong));
    box.appendChild(button("short", T.deny, answer("deny"), "deny-" + item.approvalId));
    return box;
  }

  function counted(run) {
    var done = 0, total = 0;
    for (var name in run.taskCounts) {
      total += run.taskCounts[name];
      if (name === "completed") done = run.taskCounts[name];
    }
    return total ? " · " + say(T.tasks, done, total) : "";
  }

  function firstLine(text) {
    var line = String(text || "").replace(/^\s+/, "").split("\n")[0];
    return line.length > 140 ? line.slice(0, 140) + "…" : line || T.untitled;
  }

  function home() {
    var got = {}, left = 5, mine = view;
    function part(name) {
      return function (status, data) {
        got[name] = status === 200 ? data : null;
        if (--left > 0 || view !== mine) return;
        // Nothing came: what is on screen stays, and the line above says that the connection is lost.
        if (!got.chats && !got.runs && page.firstChild) return;
        var parts = [], i;
        var asks = (got.approvals && got.approvals.approvals) || [];
        if (asks.length) parts.push(make("h2", "", T.waiting));
        for (i = 0; i < asks.length; i++) parts.push(approval(asks[i]));
        var chats = (got.chats && got.chats.threads) || [];
        var writing = (got.active && got.active.chats) || [], active = [];
        for (i = 0; i < writing.length; i++) active.push(writing[i].threadId);
        var runs = (got.runs && got.runs.runs) || [];
        parts.push(make("h2", "", T.running));
        var before = parts.length;
        for (i = 0; i < runs.length; i++) if (runs[i].status === "running") parts.push(planRow(runs[i]));
        for (i = 0; i < writing.length; i++) parts.push(chatRow({ id: writing[i].threadId, title: writing[i].title }, true));
        if (parts.length === before) parts.push(make("p", "note", T.nothing));
        parts.push(make("h2", "", T.plans));
        before = parts.length;
        for (i = 0; i < runs.length && parts.length - before < 6; i++) if (runs[i].status !== "running") parts.push(planRow(runs[i]));
        if (parts.length === before) parts.push(make("p", "note", T.none));
        parts.push(make("h2", "", T.chats));
        before = parts.length;
        for (i = 0; i < chats.length; i++) if (active.indexOf(chats[i].id) < 0) parts.push(chatRow(chats[i], false));
        if (parts.length === before) parts.push(make("p", "note", T.none));
        var devices = (got.devices && got.devices.devices) || [];
        if (devices.length) parts.push(make("h2", "", T.device));
        for (i = 0; i < devices.length; i++) {
          parts.push(make("p", devices[i].online ? "good" : "note", devices[i].name + ": " + (devices[i].online ? T.online : T.offline)));
        }
        var last = make("p");
        last.appendChild(button("short", T.whole, function () { location.href = "/?whole=1"; }, "whole"));
        last.appendChild(button("short", T.out, signOut, "out"));
        parts.push(last);
        show(parts);
      };
    }
    call("GET", "/api/agent-work/approvals", null, part("approvals"));
    call("GET", "/api/agent-work/runs?limit=20", null, part("runs"));
    call("GET", "/api/chat/threads?limit=12", null, part("chats"));
    call("GET", "/api/agent-work/running", null, part("active"));
    call("GET", "/api/devices", null, part("devices"));
  }

  function planRow(run) {
    return row(firstLine(run.goal), (T.status[run.status] || run.status) + counted(run), tone(run.status),
      function () { open({ name: "plan", id: run.id }); }, "plan-" + run.id);
  }
  function chatRow(thread, active) {
    return row(thread.title || T.untitled, active ? T.writing : new Date(thread.modifiedAt || thread.updatedAt).toLocaleString(),
      active ? "wait" : "", function () { open({ name: "chat", id: thread.id }); }, "chat-" + thread.id);
  }
  function backButton() {
    return button("short", "← " + T.back, function () { open({ name: "home" }); }, "back");
  }

  function plan(id) {
    var mine = view;
    call("GET", "/api/agent-work/runs/" + encodeURIComponent(id), null, function (status, run) {
      if (view !== mine || (status !== 200 && status !== 404)) return;
      if (status === 404) { open({ name: "home" }); return; }
      var parts = [backButton(), make("h1", "", firstLine(run.goal)), make("p", tone(run.status), T.status[run.status] || run.status)];
      var tasks = run.tasks || [];
      for (var i = 0; i < tasks.length; i++) {
        var item = make("div", "message");
        item.tabIndex = 0;
        item.setAttribute("data-key", "task-" + tasks[i].id);
        item.appendChild(make("span", "title", firstLine(tasks[i].content)));
        item.appendChild(make("span", "note " + tone(tasks[i].status), T.status[tasks[i].status] || tasks[i].status));
        if (tasks[i].error) item.appendChild(make("span", "note bad", firstLine(tasks[i].error)));
        parts.push(item);
      }
      if (run.report && run.status !== "running") {
        parts.push(make("h2", "", T.report));
        var report = make("div", "message", run.report);
        report.tabIndex = 0;
        report.setAttribute("data-key", "report");
        parts.push(report);
      }
      show(parts);
    });
  }

  /** The branch that ends with the newest message, as the chat page shows it. */
  function branch(messages) {
    var byId = {}, last = null, path = [];
    for (var i = 0; i < messages.length; i++) {
      byId[messages[i].id] = messages[i];
      if (!last || messages[i].createdAt >= last.createdAt) last = messages[i];
    }
    while (last && path.length <= messages.length) { path.unshift(last); last = byId[last.parentId]; }
    return path;
  }

  /** The words of a reply while it is written; they are in the stored message only at its end. */
  function follow(mine, run) {
    if (!mine.live || mine.live.run !== run) mine.live = { run: run, text: "", at: 0, request: null };
    var live = mine.live;
    if (live.request) return;
    var request = new XMLHttpRequest(), read = 0;
    live.request = request;
    request.open("POST", "/api/inference/chat-runs/" + encodeURIComponent(run) + "/events?after=" + live.at, true);
    request.setRequestHeader("Authorization", "Bearer " + kept("token"));
    function take() {
      var end = request.responseText.lastIndexOf("\n\n");
      if (request.status !== 200 || end < read) return;
      var events = request.responseText.slice(read, end).split("\n\n");
      read = end + 2;
      for (var i = 0; i < events.length; i++) {
        var data = /^data: (.*)$/m.exec(events[i]);
        if (!data) continue;
        var event = JSON.parse(data[1]), choice = ((event.payload || {}).choices || [])[0];
        live.at = event.seq;
        if (choice && choice.delta && choice.delta.content) live.text += choice.delta.content;
      }
      var box = document.getElementById("live");
      if (view === mine && box) {
        var below = document.documentElement.scrollHeight - window.pageYOffset - window.innerHeight;
        box.textContent = live.text;
        if (below < 80) window.scrollTo(0, document.documentElement.scrollHeight);
      }
    }
    request.onprogress = take;
    request.onloadend = function () {
      if (request.responseText) take();
      live.request = null;
      if (view === mine) setTimeout(function () { if (view === mine) draw(); }, 700);
    };
    request.send(null);
  }

  function chat(id) {
    var mine = view, at = encodeURIComponent(id);
    call("GET", "/api/inference/chat-runs/active?threadId=" + at, null, function (runStatus, active) {
      if (view !== mine) return;
      call("GET", "/api/chat/threads/" + at + "/messages", null, function (status, data) {
        if (view !== mine || (status !== 200 && status !== 404)) return;
        if (status === 404) { open({ name: "home" }); return; }
        var parts = [backButton()], runs = (active && active.runs) || [];
        if (runs.length) {
          parts.push(button("short", T.stop, act("POST", "/api/inference/chat-runs/" + encodeURIComponent(runs[0].id) + "/cancel"), "stop"));
        }
        var path = branch(data.messages || []);
        // The end of a long chat is what one looks for, and all of it is slow on a TV.
        if (path.length > 30) path = path.slice(path.length - 30);
        for (var i = 0; i < path.length; i++) {
          var mineToo = path[i].role === "user";
          var box = make("div", mineToo ? "message mine" : "message");
          box.tabIndex = 0;
          box.setAttribute("data-key", "message-" + path[i].id);
          if (mineToo) box.appendChild(make("span", "note", T.you));
          var content = path[i].content || [];
          if (runs.length && !mineToo && i === path.length - 1) {
            follow(mine, runs[0].id);
            var words = make("div", "", mine.live.text);
            words.id = "live";
            box.appendChild(words);
            content = [];
          }
          for (var j = 0; j < content.length; j++) {
            if (content[j].type === "text") box.appendChild(make("div", "", content[j].text));
            else if (content[j].type === "tool-call") box.appendChild(make("span", "note", say(T.used, content[j].toolName)));
          }
          parts.push(box);
        }
        if (runs.length) parts.push(make("p", "wait", T.writing));
        show(parts);
        if (mine.opened) return;
        mine.opened = true;
        var boxes = page.querySelectorAll(".message");
        if (boxes.length) boxes[boxes.length - 1].focus();
        window.scrollTo(0, document.documentElement.scrollHeight);
      });
    });
  }

  // --- changes made elsewhere ----------------------------------------------------------------------

  function listen(mine) {
    var pause = 1000;
    function again(after) { setTimeout(next, after); }
    function next() {
      if (mine !== turn || !kept("token")) return;
      call("GET", "/api/live?since=" + encodeURIComponent(topics), null, function (status, data) {
        if (status !== 200) {
          state.textContent = T.lost;
          topics = "";
          again(pause);
          pause = Math.min(pause * 2, 15000);
          return;
        }
        pause = 1000;
        state.textContent = T.live;
        var list = [];
        for (var name in data.topics) list.push(name + ":" + data.topics[name]);
        var now = list.join(",");
        if (now !== topics) { topics = now; draw(); }
        again(700);
      }, 40000);
    }
    next();
  }

  // --- the remote control --------------------------------------------------------------------------

  function reachable() {
    var all = page.querySelectorAll("button, input, .message"), found = [];
    for (var i = 0; i < all.length; i++) if (!all[i].disabled) found.push(all[i]);
    return found;
  }

  /** The nearest thing in the direction of the arrow; a tall message is scrolled through first. */
  function move(key) {
    var from = document.activeElement, all = reachable(), best = null, least = Infinity;
    if (!from || all.indexOf(from) < 0) return all[0];
    var a = from.getBoundingClientRect();
    if (key === "down" && a.bottom > window.innerHeight) return window.scrollBy(0, window.innerHeight * 0.6);
    if (key === "up" && a.top < 0) return window.scrollBy(0, -window.innerHeight * 0.6);
    for (var i = 0; i < all.length; i++) {
      if (all[i] === from) continue;
      var b = all[i].getBoundingClientRect();
      var down = b.top - a.top, right = b.left - a.left;
      var ahead = key === "down" ? down : key === "up" ? -down : key === "right" ? right : -right;
      var aside = Math.abs(key === "down" || key === "up" ? right : down);
      if (ahead < 5) continue;
      if ((key === "left" || key === "right") && aside > a.height) continue;
      if (ahead + aside * 0.3 < least) { least = ahead + aside * 0.3; best = all[i]; }
    }
    return best;
  }

  var ARROWS = { 37: "left", 38: "up", 39: "right", 40: "down" };
  document.onkeydown = function (event) {
    var typing = /^input$/i.test((document.activeElement || {}).tagName || "");
    // Escape, and the back key of webOS (461) and Tizen (10009) remotes.
    if (event.keyCode === 27 || event.keyCode === 461 || event.keyCode === 10009) {
      if (view.name !== "home" && view.name !== "signIn") { event.preventDefault(); open({ name: "home" }); }
      return;
    }
    var key = ARROWS[event.keyCode];
    if (!key || (typing && (key === "left" || key === "right"))) return;
    event.preventDefault();
    var next = move(key);
    if (next) next.focus();
  };

  if (kept("token")) { draw(); listen(turn); } else signIn("");
})();
