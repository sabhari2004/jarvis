import json
import os
import sqlite3
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import numpy as np


class TestDailyChatsModesAndScreenshotFixes(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self.tmpdir.name, "memory.db")
        self.cfg_path = os.path.join(self.tmpdir.name, "config.json")
        self.perms_path = os.path.join(self.tmpdir.name, "permissions.json")

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_legacy_clear_daily_sessions_continue_and_create_new_chat(self):
        import jarvis

        # Seed a legacy DB without daily_chat_reset_v1
        con = sqlite3.connect(self.db_path)
        con.executescript(
            """
            CREATE TABLE turns (id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, role TEXT, content TEXT);
            CREATE TABLE actions (id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, command TEXT, result TEXT);
            CREATE TABLE facts (id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, text TEXT);
            CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT);
            INSERT INTO turns(ts, role, content) VALUES (1.0, 'user', 'old noisy message');
            INSERT INTO actions(ts, command, result) VALUES (1.0, 'old', 'old action');
            """
        )
        con.commit()
        con.close()

        orig_db = jarvis._db
        orig_sid = jarvis._active_session_id["id"]
        orig_mem = list(jarvis.chat_memory)
        try:
            with patch.object(jarvis, "JARVIS_DIR", self.tmpdir.name), \
                 patch.object(jarvis, "DB_PATH", self.db_path), \
                 patch.object(jarvis, "CONFIG_PATH", self.cfg_path), \
                 patch("jarvis.memory_manager.clear_persona_turns"), \
                 patch("jarvis.memory_manager.clear_persona_facts"), \
                 patch("jarvis.memory_manager.add_turn"):
                jarvis.bootstrap_memory()

                # Legacy cluttered turns/actions must be completely cleared first
                self.assertEqual(jarvis.mem_count(), 0)
                first_sid = jarvis.current_chat_session_id()
                self.assertEqual(first_sid, jarvis._today_key())

                # Add today's turns and reopen -> continues today's chat automatically
                jarvis.mem_add_turn("user", "explain BFS")
                jarvis.mem_add_turn("assistant", "BFS explores level by level.")
                jarvis._active_session_id["id"] = ""
                jarvis.chat_memory.clear()
                jarvis.bootstrap_memory()

                self.assertEqual(jarvis.current_chat_session_id(), first_sid)
                recent = jarvis.mem_recent_turns(8)
                self.assertEqual(len(recent), 2)
                self.assertEqual(recent[0]["content"], "explain BFS")

                # Voice/text "create new chat" creates a second session for today and keeps the first
                fake_win = MagicMock()
                with patch("jarvis.respond") as resp_mock, patch("jarvis.ui_eval"):
                    handled = jarvis.handle_chat_session_command(fake_win, "create new chat", "create new chat")
                self.assertTrue(handled)
                second_sid = jarvis.current_chat_session_id()
                self.assertNotEqual(second_sid, first_sid)
                self.assertTrue(second_sid.startswith(jarvis._today_key() + "_"))
                self.assertEqual(len(jarvis.mem_recent_turns(8)), 0)
                self.assertIn("new chat", resp_mock.call_args[0][1].lower())

                sessions = jarvis.list_chat_sessions()
                self.assertEqual(len(sessions), 2)
        finally:
            jarvis._db = orig_db
            jarvis._active_session_id["id"] = orig_sid
            jarvis.chat_memory[:] = orig_mem

    def test_export_chat_to_document_writes_real_file(self):
        import jarvis

        orig_db = jarvis._db
        orig_sid = jarvis._active_session_id["id"]
        orig_mem = list(jarvis.chat_memory)
        orig_last_file = dict(jarvis._last_created_file)
        docs_dir = os.path.join(self.tmpdir.name, "Documents")
        os.makedirs(docs_dir, exist_ok=True)
        try:
            with patch.object(jarvis, "JARVIS_DIR", self.tmpdir.name), \
                 patch.object(jarvis, "DB_PATH", self.db_path), \
                 patch.object(jarvis, "CONFIG_PATH", self.cfg_path), \
                 patch("jarvis.memory_manager.clear_persona_turns"), \
                 patch("jarvis.memory_manager.clear_persona_facts"), \
                 patch("jarvis.memory_manager.add_turn"), \
                 patch("jarvis.user_folder", return_value=docs_dir), \
                 patch("jarvis.access_level", return_value="FULL"):
                jarvis.bootstrap_memory()
                jarvis.mem_add_turn("user", "Hello Jarvis")
                jarvis.mem_add_turn("assistant", "Hello, ready to assist.")

                fake_win = MagicMock()
                with patch("jarvis.respond") as resp_mock, patch("jarvis.ui_eval"):
                    handled = jarvis.handle_chat_session_command(
                        fake_win,
                        "can you store the entire chat as a text file in a document",
                        "Can you store the entire chat as a text file in a document",
                    )
                self.assertTrue(handled)
                saved_path = jarvis._last_created_file["path"]
                self.assertTrue(os.path.isfile(saved_path))
                with open(saved_path, encoding="utf-8") as f:
                    body = f.read()
                self.assertIn("You: Hello Jarvis", body)
                self.assertIn("JARVIS: Hello, ready to assist.", body)
                self.assertIn(saved_path, resp_mock.call_args[0][1])
        finally:
            jarvis._db = orig_db
            jarvis._active_session_id["id"] = orig_sid
            jarvis.chat_memory[:] = orig_mem
            jarvis._last_created_file.update(orig_last_file)

    def test_new_modes_quiet_compact_coder_study_fast(self):
        import jarvis

        orig_mode = jarvis.current_personality()
        orig_quiet = jarvis.quiet_mode_on()
        orig_compact = jarvis.compact_mode_on()
        try:
            with patch.object(jarvis, "CONFIG_PATH", self.cfg_path), \
                 patch("jarvis.ui_eval"), \
                 patch("jarvis.respond") as resp_mock:
                for phrase, expected in (
                    ("switch to coder mode", "coder"),
                    ("switch to study mode", "study"),
                    ("switch to fast mode", "fast"),
                ):
                    self.assertTrue(jarvis.handle_personality_command(MagicMock(), phrase))
                    self.assertEqual(jarvis.current_personality(), expected)

                self.assertTrue(jarvis.handle_mode_command(MagicMock(), "quiet mode"))
                self.assertTrue(jarvis.quiet_mode_on())
                with patch("jarvis.voice_manager.synthesize_and_play") as tts_mock:
                    self.assertTrue(jarvis.speak("Should stay silent"))
                    tts_mock.assert_not_called()

                self.assertTrue(jarvis.handle_mode_command(MagicMock(), "compact mode"))
                self.assertTrue(jarvis.compact_mode_on())
                self.assertTrue(jarvis.handle_mode_command(MagicMock(), "compact mode off"))
                self.assertFalse(jarvis.compact_mode_on())
                self.assertTrue(jarvis.handle_mode_command(MagicMock(), "quiet mode off"))
                self.assertFalse(jarvis.quiet_mode_on())
                self.assertTrue(resp_mock.called)
        finally:
            jarvis.set_personality(orig_mode, persist=False)
            jarvis.set_quiet_mode(orig_quiet, persist=False)
            jarvis.set_compact_mode(orig_compact, persist=False)

    def test_compact_hud_elements_and_controls(self):
        import jarvis

        for token in (
            'id="hud-header"',
            'id="modes-drawer"',
            'id="log-drawer"',
            'id="chat-sessions"',
            'id="bottom-dock"',
            'id="btn-quiet"',
            'id="btn-compact"',
            'id="btn-new-chat"',
            'id="btn-save-chat"',
            'id="btn-clear-chat"',
            "body.compact-hud",
            "setQuietState",
            "setCompactState",
            "setModeState",
            "loadChatLog",
            "setChatSessions",
        ):
            self.assertIn(token, jarvis.HTML_GUI)

    def test_screenshot_regressions_voice_theme_stt_and_audio_diag(self):
        import jarvis
        import ollama_service

        fake_win = MagicMock()
        # 1) "change it into default" and "colour default" must change theme color to gold, not voice
        with patch("jarvis.apply_theme") as theme_mock, \
             patch("jarvis.set_voice") as voice_mock, \
             patch("jarvis.respond"):
            jarvis._process_command("change UI colour to red", fake_win, source="chat")
            jarvis._process_command("change it into default", fake_win, source="chat")
            jarvis._process_command("i mean don't chage the Voice model i asked colour default", fake_win, source="chat")
        voice_mock.assert_not_called()
        self.assertEqual([c[0][0] for c in theme_mock.call_args_list], ["red", "gold", "gold"])

        # 2) Diagnostic phrase mentioning voice manager must not hijack voice switcher
        self.assertFalse(
            jarvis.handle_voice_command(
                fake_win,
                jarvis.normalize("So the issue is, like, voice manager, Piper synthesis test successful"),
                "So the issue is, like, voice manager, Piper synthesis test successful",
            )
        )

        # 3) "i can't hear you" triggers real audio diagnostic instead of LLM "text-based AI"
        with patch("jarvis.respond") as diag_resp:
            self.assertTrue(jarvis.handle_audio_diagnostic(fake_win, "i cant hear you can you"))
        self.assertNotIn("text-based", diag_resp.call_args[0][1].lower())

        # 4) Unicode repetition & filler hallucinations dropped; unexpected Arabic burst retries English
        self.assertEqual(jarvis._strip_hallucination("وانا كم! وانا كم"), "")
        self.assertEqual(jarvis._strip_hallucination("Oh."), "")

        class _Info:
            def __init__(self, lang, prob):
                self.language = lang
                self.language_probability = prob

        calls = []
        def _fake_transcribe(_audio, **kw):
            calls.append(kw.get("language"))
            if kw.get("language") is None:
                return [MagicMock(text="وانا كم", no_speech_prob=0.2, avg_logprob=-0.6)], _Info("ar", 0.80)
            return [MagicMock(text="open the browser", no_speech_prob=0.05, avg_logprob=-0.25)], _Info("en", 0.99)

        fake_whisper = MagicMock()
        fake_whisper.transcribe.side_effect = _fake_transcribe
        with patch.dict(jarvis._runtime_stt_language, {"lang": None}):
            txt = jarvis.transcribe_audio(fake_whisper, np.zeros(3200, dtype=np.float32), beam_size=2)
        self.assertEqual(calls, [None, "en"])
        self.assertEqual(txt, "open the browser")

        # 5) Truncated decide_action chat reply falls back so chat_streaming finishes cleanly
        trunc_resp = MagicMock(status_code=200)
        trunc_resp.json.return_value = {
            "message": {"content": '{"mode": "chat", "tool": null, "args": {}, "reply": "Can you please try again or would you like me"}'}
        }
        with patch("ollama_service.requests.post", return_value=trunc_resp):
            dec = ollama_service.decide_action("jarvis", "hello")
        self.assertTrue(dec["fallback"])
        self.assertEqual(dec["reply"], "")

    def test_2026_12_18_speech_cutoff_hysteresis_anti_roleplay_agy_and_desktop_query(self):
        import jarvis
        import ollama_service

        # 1) Continuation hysteresis keeps softer trailing syllables (~200 RMS after 600 RMS onset)
        quiet = (np.full(jarvis.CHUNK, 110, dtype=np.int16)).tobytes()  # base_floor=110 -> onset thr=264, cont thr=181.5
        onset = (np.full(jarvis.CHUNK, 600, dtype=np.int16)).tobytes()
        soft_tail = (np.full(jarvis.CHUNK, 210, dtype=np.int16)).tobytes()  # between cont(181.5) and onset(264)!

        class _HystMic:
            def __init__(self, chunks):
                self._it = iter(chunks)
            def get_read_available(self):
                return 0
            def read(self, _n, exception_on_overflow=False):
                return next(self._it)

        arr = jarvis.record_audio(
            _HystMic([quiet] * 12 + [onset] * 3 + [soft_tail] * 8 + [quiet] * 10),
            max_seconds=5,
            silence_seconds=0.4,
            start_timeout=3.0,
            return_array=True,
            pre_roll_ms=160,
        )
        self.assertIsNotNone(arr)
        # All 8 soft_tail chunks must stay captured (>= 11 chunks total) instead of cutting off after 0.4s
        self.assertGreaterEqual(len(arr), 11 * jarvis.CHUNK)

        # 2) Fake action roleplay from LLM is detected and rejected in decide_action + memory scrub
        roleplay = (
            "I'll open the AGY (Advanced Geospatial Engine) in the terminal. "
            "Let me start by opening AGY... (opening AGY in terminal) ...and navigating to the project folder..."
        )
        self.assertTrue(ollama_service.is_fake_action_roleplay(roleplay))
        self.assertTrue(ollama_service.is_corrupt_memory_text(roleplay))
        rp_resp = MagicMock(status_code=200)
        rp_resp.json.return_value = {
            "message": {"content": json.dumps({"mode": "chat", "tool": None, "args": {}, "reply": roleplay})}
        }
        with patch("ollama_service.requests.post", return_value=rp_resp):
            dec_rp = ollama_service.decide_action("jarvis", "open agy")
        self.assertTrue(dec_rp["fallback"])
        self.assertEqual(dec_rp["reply"], "")

        # 3) "So open AGUI and in the folder named as a personal project..." launches real AGY in folder
        fake_win = MagicMock()
        proj_dir = os.path.join(self.tmpdir.name, "personal project")
        os.makedirs(proj_dir, exist_ok=True)
        with patch.object(jarvis, "HOME", self.tmpdir.name), \
             patch("jarvis.find_cli_app", return_value="/home/sabhari/.local/bin/agy"), \
             patch("jarvis.access_level", return_value="FULL"), \
             patch("jarvis._launch_cli_in_terminal", return_value=(True, ["xfce4-terminal"])) as launch_mock, \
             patch("jarvis._append_conversation_turn"), \
             patch("jarvis.respond") as agy_resp:
            handled = jarvis.handle_agy_cli_command(
                fake_win,
                "So open AGUI and in the folder named as a personal project And then create 3D design right now by prompting",
                "so open agui and in the folder named as a personal project and then create 3d design right now by prompting",
            )
        self.assertTrue(handled)
        launch_mock.assert_called_once_with("agy", cwd=proj_dir)
        self.assertIn("personal project", agy_resp.call_args[0][1].lower())

        # Missing folder reports honestly instead of pretending to navigate
        with patch.object(jarvis, "HOME", self.tmpdir.name), \
             patch("jarvis.find_cli_app", return_value="/home/sabhari/.local/bin/agy"), \
             patch("jarvis._launch_cli_in_terminal") as no_launch, \
             patch("jarvis._append_conversation_turn"), \
             patch("jarvis.respond") as miss_resp:
            handled_miss = jarvis.handle_agy_cli_command(
                fake_win,
                "open agy in the folder named nonexistent_xyz",
                "open agy in the folder named nonexistent_xyz",
            )
        self.assertTrue(handled_miss)
        no_launch.assert_not_called()
        self.assertIn("couldn't find", miss_resp.call_args[0][1].lower())

        # 4) "is firefox just there only right" answers from real X11 windows instead of hallucinating Edge
        with patch("jarvis._collect_open_desktop_windows", return_value=("Mozilla Firefox", ["Mozilla Firefox"])), \
             patch("jarvis.mem_add_turn"), \
             patch("jarvis.respond") as desk_resp:
            handled_desk = jarvis.handle_desktop_context_question(
                fake_win,
                "is firefox just there only right",
                "is firefox just there only right",
            )
        self.assertTrue(handled_desk)
        self.assertIn("Mozilla Firefox", desk_resp.call_args[0][1])
        self.assertNotIn("edge", desk_resp.call_args[0][1].lower())

    def test_gemini_interactions_api_offline_llama_and_1s_silence_trigger(self):
        import inspect
        import jarvis
        import ollama_service
        import network_permission
        import persona_manager
        import memory_manager

        orig_offline = network_permission.is_offline_mode()
        orig_env = {k: os.environ.get(k) for k in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "JARVIS_GEMINI_MODEL", "JARVIS_LLM_BACKEND")}
        try:
            with patch.object(persona_manager, "get_config_dir", return_value=self.tmpdir.name), \
                 patch.object(memory_manager, "_db", None), \
                 patch.object(memory_manager, "DB_PATH", os.path.join(self.tmpdir.name, "mem_iso.db")), \
                 patch.object(jarvis, "CONFIG_PATH", os.path.join(self.tmpdir.name, "jarvis_cfg.json")), \
                 patch.object(ollama_service, "_config_file_candidates", return_value=[os.path.join(self.tmpdir.name, "cfg.json")]):

                # 1) Model normalization upgrades legacy/alias strings to current Gemini 3.5 / 4 models
                self.assertEqual(ollama_service.normalize_gemini_model(None), "gemini-3.5-flash-lite")
                self.assertEqual(ollama_service.normalize_gemini_model("gemini-2.5-flash"), "gemini-4-hydrogen")
                self.assertEqual(ollama_service.normalize_gemini_model("gemini-1.5-pro"), "gemini-4-hydrogen")
                self.assertEqual(ollama_service.normalize_gemini_model("neon"), "gemini-4-neon")
                self.assertEqual(ollama_service.normalize_gemini_model("carbon"), "gemini-4-carbon")
                self.assertEqual(ollama_service.normalize_gemini_model("flash-lite"), "gemini-3.5-flash-lite")

                # 2) Configure Gemini API key in isolated config & enable online mode (fastest default)
                ollama_service.set_gemini_config(
                    api_key="AIzaSyDummyTestKey12345678901234567890",
                    model="gemini-3.5-flash-lite",
                    backend="auto",
                    ollama_model="llama3.2:3b",
                )
                network_permission.set_offline_lock(False)
                self.assertTrue(ollama_service.is_gemini_active())

                # 3) Interactions API REST unary + secret redaction + Api-Revision header check
                captured = {}
                fake_resp = MagicMock(status_code=200)
                fake_resp.json.return_value = {
                    "id": "int_1",
                    "status": "completed",
                    "steps": [{"type": "model_output", "content": [{"type": "text", "text": "Hello from Gemini."}]}],
                }
                def _fake_post(url, headers=None, json=None, stream=False, timeout=20):
                    captured["url"] = url
                    captured["headers"] = headers
                    captured["json"] = json
                    return fake_resp

                with patch.dict("sys.modules", {"google": None}), \
                     patch("ollama_service.requests.post", side_effect=_fake_post):
                    out = ollama_service.call_gemini_chat([
                        {"role": "system", "content": "Be concise."},
                        {"role": "user", "content": "My keys are AIzaSyDummySecret1234567890123456789012 and AQ.AbDummyTestSecret1234567890123456789012345678"},
                    ])
                self.assertEqual(out, "Hello from Gemini.")
                self.assertEqual(captured["url"], "https://generativelanguage.googleapis.com/v1/interactions")
                self.assertEqual(captured["headers"]["Api-Revision"], "2026-05-20")
                self.assertEqual(captured["json"]["model"], "gemini-3.5-flash-lite")
                self.assertEqual(captured["json"]["generation_config"].get("thinking_level"), "minimal")
                self.assertGreaterEqual(captured["json"]["generation_config"].get("max_output_tokens", 0), 512)
                self.assertEqual(captured["json"]["input"][0]["type"], "user_input")
                sent_user = captured["json"]["input"][0]["content"][0]["text"]
                self.assertNotIn("AIzaSyDummySecret", sent_user)
                self.assertNotIn("AQ.AbDummyTestSecret", sent_user)
                self.assertIn("[hidden]", sent_user)

                # Automatic 503/429 fallback to gemini-4-hydrogen
                busy_resp = MagicMock(status_code=503)
                ok_fb_resp = MagicMock(status_code=200)
                ok_fb_resp.json.return_value = {
                    "steps": [{"type": "model_output", "content": [{"type": "text", "text": "Fallback OK."}]}]
                }
                with patch.dict("sys.modules", {"google": None}), \
                     patch("ollama_service.requests.post", side_effect=[busy_resp, ok_fb_resp]) as fb_post:
                    fb_out = ollama_service.call_gemini_chat([{"role": "user", "content": "hi"}])
                self.assertEqual(fb_out, "Fallback OK.")
                self.assertEqual(
                    [c.kwargs["json"]["model"] for c in fb_post.call_args_list],
                    ["gemini-3.5-flash-lite", "gemini-4-hydrogen"],
                )

                # 4) Interactions API SSE streaming parses step.delta text events
                sse_lines = [
                    'data: {"event_type":"step.start","type":"model_output"}',
                    'data: {"event_type":"step.delta","delta":{"type":"text","text":"Fast "}}',
                    'data: {"event_type":"step.delta","delta":{"type":"text","text":"reply."}}',
                    'data: {"event_type":"interaction.completed"}',
                ]
                sse_resp = MagicMock(status_code=200)
                sse_resp.iter_lines.return_value = sse_lines
                sse_ctx = MagicMock()
                sse_ctx.__enter__.return_value = sse_resp
                sse_ctx.__exit__.return_value = False
                streamed = []
                with patch.dict("sys.modules", {"google": None}), \
                     patch("ollama_service.requests.post", return_value=sse_ctx):
                    s_out = ollama_service.call_gemini_chat(
                        [{"role": "user", "content": "hi"}],
                        stream_chunk_cb=streamed.append,
                    )
                self.assertEqual(s_out, "Fast reply.")
                self.assertEqual(streamed, ["Fast ", "reply."])

                # 5) Switching to offline / Llama blocks all Gemini HTTP calls and falls back to Ollama
                fake_win = MagicMock()
                with patch("jarvis.respond") as sw_resp, \
                     patch("jarvis.ui_eval"), \
                     patch("ollama_service.warm_local_ollama", return_value=True):
                    handled_off = jarvis.handle_brain_network_command(
                        fake_win,
                        "switch it to offline and use llama",
                        "switch it to offline and use llama",
                    )
                    # Also test exact phrase from user: "switch it to offline" and "use llama"
                    handled_off = jarvis.handle_brain_network_command(fake_win, "switch it to offline", "switch it to offline")
                    handled_llama = jarvis.handle_brain_network_command(fake_win, "use llama", "use llama")
                self.assertTrue(handled_off)
                self.assertTrue(handled_llama)
                self.assertTrue(network_permission.is_offline_mode())
                self.assertFalse(ollama_service.is_gemini_active())

                with patch("ollama_service.requests.post") as post_mock:
                    post_mock.return_value = MagicMock(
                        status_code=200,
                        json=lambda: {"message": {"content": "Offline Llama reply."}},
                    )
                    chat_out = ollama_service.generate_chat("jarvis", "hi offline")
                self.assertEqual(chat_out, "Offline Llama reply.")
                # Must hit local Ollama only, never generativelanguage.googleapis.com
                self.assertTrue(all("googleapis.com" not in str(c) for c in post_mock.call_args_list))

                # Switch back online to Gemini 4 Neon via command & verify self-awareness + anti-sir guard
                with patch("jarvis.respond"), patch("jarvis.ui_eval"):
                    handled_on = jarvis.handle_brain_network_command(fake_win, "use gemini neon", "use gemini neon")
                self.assertTrue(handled_on)
                self.assertFalse(network_permission.is_offline_mode())
                self.assertEqual(ollama_service.get_gemini_model(), "gemini-4-neon")
                self.assertTrue(ollama_service.is_gemini_active())
                self.assertIn("gemini-4-neon", jarvis.build_system_prompt().lower())
                self.assertTrue(jarvis.is_model_stack_question(
                    jarvis.normalize("So what are you doing right now? Can you just tell me, What is the current model that your using right now")
                ))
                sir_resp = MagicMock(status_code=200)
                sir_resp.json.return_value = {
                    "steps": [{"type": "model_output", "content": [{"type": "text", "text": json.dumps({"mode": "chat", "tool": None, "args": {}, "reply": "All good, sir."})}]}]
                }
                with patch.dict("sys.modules", {"google": None}), \
                     patch("ollama_service.requests.post", return_value=sir_resp):
                    dec_sir = ollama_service.decide_action("jarvis", "how is it going")
                self.assertTrue(dec_sir["fallback"])

            # 6) 1-second silence end-of-speech trigger defaults & HUD controls
            sig = inspect.signature(jarvis.record_audio)
            self.assertLessEqual(sig.parameters["silence_seconds"].default, 0.85)

            quiet = (np.full(jarvis.CHUNK, 110, dtype=np.int16)).tobytes()
            loud = (np.full(jarvis.CHUNK, 900, dtype=np.int16)).tobytes()
            # 12 initial quiet + 4 loud + ~15 quiet (0.96s at 64ms/chunk) + sentinel (must NOT consume more than ~1s silence!)
            class _FastSilenceMic:
                def __init__(self, chunks):
                    self.reads = 0
                    self._chunks = chunks
                def read(self, _n, exception_on_overflow=False):
                    if self.reads >= len(self._chunks):
                        raise AssertionError("record_audio waited too long instead of stopping near ~0.8s silence!")
                    c = self._chunks[self.reads]
                    self.reads += 1
                    return c

            mic = _FastSilenceMic([quiet] * 12 + [loud] * 4 + [quiet] * 16)
            arr = jarvis.record_audio(mic, max_seconds=10, start_timeout=3.0, return_array=True)
            self.assertIsNotNone(arr)
            # Stopped right after ~0.8s trailing silence (13 chunks <= 14 reads after speech)
            self.assertLessEqual(mic.reads, 31)

            for tok in ('id="btn-net"', 'id="gemini-key-inp"', 'id="gemini-model-sel"', 'id="ollama-model-sel"', "setNetState", "setGeminiState"):
                self.assertIn(tok, jarvis.HTML_GUI)
        finally:
            network_permission.set_offline_lock(orig_offline)
            for k, v in orig_env.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v


if __name__ == "__main__":
    unittest.main()
