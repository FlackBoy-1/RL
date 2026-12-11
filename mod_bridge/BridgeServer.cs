using System;
using System.Globalization;
using System.IO;
using System.Runtime.InteropServices;
using System.Net;
using System.Net.Sockets;
using System.Text;
using System.Text.RegularExpressions;
using System.Threading;
using HarmonyLib;
using Rewired;
using UnityEngine;

namespace CupheadRLBridge
{
    public class BridgeServer
    {
        private readonly int _port;
        private TcpListener _listener;
        private Thread _acceptThread;
        private volatile bool _running;

        public BridgeServer(int port = 5000)
        {
            _port = port;
        }

        public void Start()
        {
            _running = true;
            _listener = new TcpListener(IPAddress.Loopback, _port);
            _listener.Start();
            _acceptThread = new Thread(AcceptLoop) { IsBackground = true };
            _acceptThread.Start();
            Plugin.Log.LogInfo("BridgeServer слушает 127.0.0.1:" + _port);
        }

        private void AcceptLoop()
        {
            while (_running)
            {
                try
                {
                    TcpClient client = _listener.AcceptTcpClient();
                    client.NoDelay = true;
                    Thread clientThread = new Thread(() => HandleClient(client)) { IsBackground = true };
                    clientThread.Start();
                }
                catch (Exception)
                {
                    if (_running) Thread.Sleep(100);
                }
            }
        }

        private void HandleClient(TcpClient client)
        {
            Plugin.Log.LogInfo("Python TelemetryClient подключился к BridgeServer.");
            try
            {
                using (client)
                using (NetworkStream stream = client.GetStream())
                {
                    byte[] header = new byte[4];
                    while (_running && client.Connected)
                    {
                        if (!ReadExact(stream, header, 4)) break;
                        int length = (header[0] << 24) | (header[1] << 16) | (header[2] << 8) | header[3];
                        if (length <= 0 || length > 1024 * 1024) break;

                        byte[] body = new byte[length];
                        if (!ReadExact(stream, body, length)) break;

                        string json = Encoding.UTF8.GetString(body);
                        bool sentTelemetry = false;
                        string reply = ProcessMessage(json, out sentTelemetry);
                        if (reply != null)
                        {
                            byte[] outBytes = Encoding.UTF8.GetBytes(reply);
                            byte[] outHeader = new byte[4];
                            outHeader[0] = (byte)((outBytes.Length >> 24) & 0xFF);
                            outHeader[1] = (byte)((outBytes.Length >> 16) & 0xFF);
                            outHeader[2] = (byte)((outBytes.Length >> 8) & 0xFF);
                            outHeader[3] = (byte)(outBytes.Length & 0xFF);
                            stream.Write(outHeader, 0, 4);
                            stream.Write(outBytes, 0, outBytes.Length);
                            stream.Flush();

                            if (sentTelemetry)
                            {
                                lock (Plugin.StateLock)
                                {
                                    Plugin.State.PendingBossDamage = 0f;
                                    Plugin.State.PendingMinionDamage = 0f;
                                    Plugin.State.PendingDamageTaken = 0;
                                    Plugin.State.PendingParries = 0;
                                    Plugin.State.PendingPhaseChange = false;
                                }
                            }
                        }
                    }
                }
            }
            catch (Exception ex)
            {
                Plugin.Log.LogInfo("Клиент отключился: " + ex.Message);
            }
            finally
            {
                lock (Plugin.StateLock)
                {
                    Plugin.State.EpisodeActive = false;
                    Plugin.State.ActHorizontal = 0;
                    Plugin.State.ActVertical = 0;
                    Plugin.State.ActJump = false;
                    Plugin.State.ActSpecial = 0;
                    Plugin.State.TargetTimeScale = 1.0f;
                }
            }
        }

        private static bool ReadExact(NetworkStream stream, byte[] buf, int count)
        {
            int offset = 0;
            while (offset < count)
            {
                int read = stream.Read(buf, offset, count - offset);
                if (read <= 0) return false;
                offset += read;
            }
            return true;
        }
        private string ProcessMessage(string json, out bool isTelemetryReply)
        {
            isTelemetryReply = false;
            string msgType = ExtractString(json, "type");
            if (msgType == "init")
            {
                lock (Plugin.StateLock)
                {
                    Plugin.State.BestReward = 0f;
                    Plugin.State.EpisodeReward = 0f;
                    Plugin.State.AttemptCount = 0;
                    Plugin.State.PendingBossDamage = 0f;
                    Plugin.State.PendingMinionDamage = 0f;
                    Plugin.State.PendingDamageTaken = 0;
                    Plugin.State.PendingParries = 0;
                    Plugin.State.PendingPhaseChange = false;
                    Patch_Timeline_DealDamage.LastTimelineDamage = 0f;
                }
                return null;
            }

            if (msgType == "action")
            {
                int h = ExtractInt(json, "horizontal", 0);
                int v = ExtractInt(json, "vertical", 0);
                int j = ExtractInt(json, "jump_parry", 0);
                int s = ExtractInt(json, "special", 0);
                float epRew = ExtractFloat(json, "ep_reward", float.NaN);

                FrameCaptureWorker.PrepareNextFrameWait();
                lock (Plugin.StateLock)
                {
                    Plugin.State.ActHorizontal = h;
                    Plugin.State.ActVertical = v;
                    Plugin.State.ActJump = j > 0;
                    Plugin.State.ActSpecial = s;
                    if (!float.IsNaN(epRew))
                    {
                        Plugin.State.EpisodeReward = epRew;
                        if (epRew > Plugin.State.BestReward)
                            Plugin.State.BestReward = epRew;
                    }
                }
                FrameCaptureWorker.WaitNextFrame(120);
                isTelemetryReply = true;
                return BuildTelemetryJson();
            }

            if (msgType == "query")
            {
                isTelemetryReply = true;
                return BuildTelemetryJson();
            }

            if (msgType == "reset")
            {
                int attempt = ExtractInt(json, "attempt", -1);
                lock (Plugin.StateLock)
                {
                    Plugin.State.EpisodeDone = false;
                    Plugin.State.EpisodeWon = false;
                    Plugin.State.EpisodeActive = false;
                    Plugin.State.BossHpCurrent = 0f;
                    Plugin.State.BossHpMax = 1f;
                    Plugin.State.PhaseHpPercent = 100f;
                    Plugin.State.BossPhase = 1;
                    if (attempt >= 0)
                        Plugin.State.AttemptCount = attempt;
                }
                MainThreadDispatcher.Enqueue(() => GameControl.RestartEpisode());
                return "{\"type\":\"ack\",\"cmd\":\"reset\",\"ok\":true}";
            }

            if (msgType == "time_scale")
            {
                float mult = ExtractFloat(json, "multiplier", 1.0f);
                lock (Plugin.StateLock)
                {
                    Plugin.State.TargetTimeScale = Mathf.Clamp(mult, 0.1f, 10.0f);
                }
                return "{\"type\":\"ack\",\"cmd\":\"time_scale\",\"ok\":true}";
            }

            if (msgType == "teleport")
            {
                string boss = ExtractString(json, "boss_name");
                int attempt = ExtractInt(json, "attempt", -1);
                if (attempt >= 0)
                {
                    lock (Plugin.StateLock)
                    {
                        Plugin.State.AttemptCount = attempt;
                    }
                }
                MainThreadDispatcher.Enqueue(() => GameControl.TeleportToBoss(boss));
                return "{\"type\":\"ack\",\"cmd\":\"teleport\",\"ok\":true}";
            }

            return "{\"type\":\"ack\",\"ok\":false}";
        }

        private static string BuildTelemetryJson()
        {
            lock (Plugin.StateLock)
            {
                RLState s = Plugin.State;
                float bossPct = s.BossHpMax > 0f ? (s.BossHpCurrent / s.BossHpMax) * 100f : 0f;
                float phasePct = s.BossHpMax > 0f ? s.PhaseHpPercent : 100f;

                string res = string.Format(
                    CultureInfo.InvariantCulture,
                    "{{\"type\":\"telemetry\",\"hero_hp\":{0},\"super_meter\":{1:F2},\"is_grounded\":{2},\"scene\":\"{3}\",\"level_mode\":\"{4}\",\"phase\":{5},\"boss_hp_percent\":{6:F3},\"phase_hp_percent\":{7:F3},\"boss_damage\":{8:F3},\"minion_damage\":{9:F3},\"damage_taken\":{10},\"parries\":{11},\"phase_change\":{12},\"episode_active\":{13},\"episode_done\":{14},\"episode_won\":{15},\"manual_exit\":{16},\"in_level\":{17},\"combat_active\":{18},\"is_paused\":{19},\"actual_time_scale\":{20:F2},\"attempt_id\":{21},\"episode_timer\":{22:F2}}}",
                    s.PlayerHp, s.SuperMeter, s.IsGrounded ? "true" : "false",
                    s.SceneName, s.LevelMode, s.BossPhase, bossPct, phasePct,
                    s.PendingBossDamage, s.PendingMinionDamage, s.PendingDamageTaken,
                    s.PendingParries, s.PendingPhaseChange ? "true" : "false",
                    s.EpisodeActive ? "true" : "false",
                    s.EpisodeDone ? "true" : "false",
                    s.EpisodeWon ? "true" : "false",
                    s.ManualExit ? "true" : "false",
                    s.IsInLevel ? "true" : "false",
                    s.CombatActive ? "true" : "false",
                    s.IsPaused ? "true" : "false",
                    s.ActualTimeScale,
                    s.AttemptCount,
                    s.EpisodeTimer
                );

                return res;
            }
        }

        private static string ExtractString(string json, string key)
        {
            Match m = Regex.Match(json, "\"" + key + "\"\\s*:\\s*\"([^\"]*)\"");
            return m.Success ? m.Groups[1].Value : "";
        }

        private static int ExtractInt(string json, string key, int def)
        {
            Match m = Regex.Match(json, "\"" + key + "\"\\s*:\\s*(-?\\d+)");
            int val;
            return (m.Success && int.TryParse(m.Groups[1].Value, out val)) ? val : def;
        }

        private static float ExtractFloat(string json, string key, float def)
        {
            Match m = Regex.Match(json, "\"" + key + "\"\\s*:\\s*(-?\\d+(?:\\.\\d+)?)");
            float val;
            return (m.Success && float.TryParse(m.Groups[1].Value, NumberStyles.Float, CultureInfo.InvariantCulture, out val)) ? val : def;
        }

        public void Stop()
        {
            _running = false;
            try { _listener?.Stop(); } catch { }
        }
    }
    public static class MainThreadDispatcher
    {
        private static readonly System.Collections.Generic.Queue<Action> _queue = new System.Collections.Generic.Queue<Action>();

        public static void Enqueue(Action act)
        {
            lock (_queue) { _queue.Enqueue(act); }
        }

        public static void Flush()
        {
            lock (_queue)
            {
                while (_queue.Count > 0)
                {
                    try { _queue.Dequeue()?.Invoke(); }
                    catch (Exception ex) { Plugin.Log.LogError("Ошибка MainThread: " + ex); }
                }
            }
        }
    }

    public class FrameCaptureWorker : MonoBehaviour
    {
        public const int Width = 256;
        public const int Height = 144;
        private const int FrameBytes = Width * Height * 3;
        private const int HeaderBytes = 8;

        [DllImport("kernel32.dll", SetLastError = true, CharSet = CharSet.Unicode)]
        private static extern IntPtr CreateFileMappingW(
            IntPtr hFile, IntPtr lpAttributes, uint flProtect, uint dwMaximumSizeHigh, uint dwMaximumSizeLow, string lpName);

        [DllImport("kernel32.dll", SetLastError = true)]
        private static extern IntPtr MapViewOfFile(
            IntPtr hFileMappingObject, uint dwDesiredAccess, uint dwFileOffsetHigh, uint dwFileOffsetLow, UIntPtr dwNumberOfBytesToMap);

        [DllImport("kernel32.dll", SetLastError = true)]
        private static extern bool UnmapViewOfFile(IntPtr lpBaseAddress);

        [DllImport("kernel32.dll", SetLastError = true)]
        private static extern bool CloseHandle(IntPtr hObject);

        private RenderTexture _rt;
        private Texture2D _tex;
        private Texture2D _smallTex;
        private IntPtr _hMap = IntPtr.Zero;
        private IntPtr _pView = IntPtr.Zero;
        private int _frameCounter;
        private static readonly AutoResetEvent _frameRenderedEvent = new AutoResetEvent(false);
        private CameraPostRenderHook _postHook;
        private volatile bool _capturing = true;

        private class CameraPostRenderHook : MonoBehaviour
        {
            public FrameCaptureWorker Owner;
            private void OnPostRender()
            {
                if (Owner != null) Owner.CaptureFromActiveCamera();
            }
        }

        public static void PrepareNextFrameWait()
        {
            _frameRenderedEvent.Reset();
        }

        public static void WaitNextFrame(int timeoutMs = 120)
        {
            if (PauseManager.state == PauseManager.State.Paused) return;
            _frameRenderedEvent.WaitOne(timeoutMs);
        }

        private void Start()
        {
            _rt = new RenderTexture(Width, Height, 0, RenderTextureFormat.ARGB32);
            _tex = new Texture2D(Width, Height, TextureFormat.RGB24, false);
            _smallTex = new Texture2D(Width, Height, TextureFormat.RGB24, false);

            uint totalSize = (uint)(HeaderBytes + FrameBytes);
            _hMap = CreateFileMappingW(new IntPtr(-1), IntPtr.Zero, 0x04, 0, totalSize, "CupheadRL_FrameMem");
            if (_hMap != IntPtr.Zero)
                _pView = MapViewOfFile(_hMap, 0x0002, 0, 0, (UIntPtr)totalSize);
        }

        private void Update()
        {
            MainThreadDispatcher.Flush();

            if (PauseManager.state == PauseManager.State.Paused)
            {
                _frameRenderedEvent.Set();
                return;
            }

            bool active;
            lock (Plugin.StateLock)
            {
                active = Plugin.State.EpisodeActive || Level.Current != null;
            }
            if (!active)
            {
                _frameRenderedEvent.Set();
                return;
            }

            Camera cam = Camera.main;
            if (cam != null)
            {
                if (_postHook == null || _postHook.gameObject != cam.gameObject)
                {
                    _postHook = cam.gameObject.GetComponent<CameraPostRenderHook>() ?? cam.gameObject.AddComponent<CameraPostRenderHook>();
                    _postHook.Owner = this;
                }
            }
            else
            {
                _frameRenderedEvent.Set();
            }
        }

        internal void CaptureFromActiveCamera()
        {
            if (!_capturing) return;
            try
            {
                int scrW = Screen.width;
                int scrH = Screen.height;
                if (scrW <= 0 || scrH <= 0)
                {
                    _frameRenderedEvent.Set();
                    return;
                }

                if (_tex.width != scrW || _tex.height != scrH)
                {
                    Destroy(_tex);
                    _tex = new Texture2D(scrW, scrH, TextureFormat.RGB24, false);
                }
                // OnPostRender срабатывает строго ПОСЛЕ рендера игры и ДО OnGUI() — плашки InGameOverlay в кадр не попадают
                _tex.ReadPixels(new Rect(0, 0, scrW, scrH), 0, 0, false);
                _tex.Apply(false, false);

                Graphics.Blit(_tex, _rt);

                RenderTexture prevActive = RenderTexture.active;
                RenderTexture.active = _rt;
                _smallTex.ReadPixels(new Rect(0, 0, Width, Height), 0, 0, false);
                RenderTexture.active = prevActive;

                byte[] raw = _smallTex.GetRawTextureData();
                IntPtr view = _pView;
                if (_capturing && raw != null && raw.Length == FrameBytes && view != IntPtr.Zero)
                {
                    Marshal.Copy(raw, 0, new IntPtr(view.ToInt64() + HeaderBytes), FrameBytes);
                    _frameCounter++;
                    Marshal.WriteInt32(view, 0, _frameCounter);
                    _frameRenderedEvent.Set();
                }
            }
            catch
            {
                _frameRenderedEvent.Set();
            }
        }

        private void OnDestroy()
        {
            _capturing = false;
            if (_postHook != null) Destroy(_postHook);
            IntPtr view = _pView;
            _pView = IntPtr.Zero;
            if (view != IntPtr.Zero) UnmapViewOfFile(view);
            IntPtr hMap = _hMap;
            _hMap = IntPtr.Zero;
            if (hMap != IntPtr.Zero) CloseHandle(hMap);
            if (_rt != null) Destroy(_rt);
            if (_tex != null) Destroy(_tex);
            if (_smallTex != null) Destroy(_smallTex);
        }
    }

    [HarmonyPatch(typeof(Player), "GetAxis", new Type[] { typeof(int) })]
    public static class Patch_Rewired_GetAxis
    {
        private static void Postfix(int actionId, ref float __result)
        {
            if (PauseManager.state == PauseManager.State.Paused) return;
            bool botControl = false;
            lock (Plugin.StateLock)
            {
                botControl = (Plugin.State.Mode == BridgeMode.TRAIN && Plugin.State.EpisodeActive);
                if (botControl && Level.Current != null && Level.Current.Started && !Level.Current.Ending)
                {
                    if (actionId == 0) __result = Plugin.State.ActHorizontal == 1 ? -1f : (Plugin.State.ActHorizontal == 2 ? 1f : 0f);
                    else if (actionId == 1) __result = Plugin.State.ActVertical == 1 ? 1f : (Plugin.State.ActVertical == 2 ? -1f : 0f);
                    return;
                }
            }
            // Если игрок управляет сам, но окно Cuphead не в фокусе — обнуляем ввод клавиатуры
            if (!Application.isFocused)
                __result = 0f;
        }
    }

    public static class BotInputHelper
    {
        private static readonly System.Collections.Generic.Dictionary<int, int> _lastDownFrame = new System.Collections.Generic.Dictionary<int, int>();
        private static readonly System.Collections.Generic.Dictionary<int, int> _lastUpFrame = new System.Collections.Generic.Dictionary<int, int>();
        private static readonly System.Collections.Generic.Dictionary<int, bool> _prevHeldDown = new System.Collections.Generic.Dictionary<int, bool>();
        private static readonly System.Collections.Generic.Dictionary<int, bool> _prevHeldUp = new System.Collections.Generic.Dictionary<int, bool>();

        public static bool IsBotButtonHeld(int actionId)
        {
            if (actionId == 2) return Plugin.State.ActJump;
            if (actionId == 3) return true; // Always-on Fire в бою
            if (actionId == 4) return Plugin.State.ActSpecial == 3;
            if (actionId == 6) return Plugin.State.ActSpecial == 2;
            if (actionId == 7) return Plugin.State.ActSpecial == 1;
            return false;
        }

        public static bool IsBotButtonDown(int actionId)
        {
            bool held = IsBotButtonHeld(actionId);
            bool prev = false;
            _prevHeldDown.TryGetValue(actionId, out prev);

            int curFrame = Time.frameCount;
            int triggeredFrame = -1;
            _lastDownFrame.TryGetValue(actionId, out triggeredFrame);

            if (held && !prev)
            {
                _prevHeldDown[actionId] = true;
                _lastDownFrame[actionId] = curFrame;
                return true;
            }
            if (!held)
            {
                _prevHeldDown[actionId] = false;
            }
            // Если GetButtonDown вызывается несколько раз в одном кадре Unity — возвращаем true весь этот кадр
            return held && triggeredFrame == curFrame;
        }

        public static bool IsBotButtonUp(int actionId)
        {
            bool held = IsBotButtonHeld(actionId);
            bool prev = false;
            _prevHeldUp.TryGetValue(actionId, out prev);

            int curFrame = Time.frameCount;
            int releasedFrame = -1;
            _lastUpFrame.TryGetValue(actionId, out releasedFrame);

            if (!held && prev)
            {
                _prevHeldUp[actionId] = false;
                _lastUpFrame[actionId] = curFrame;
                return true;
            }
            if (held)
            {
                _prevHeldUp[actionId] = true;
            }
            // Если GetButtonUp вызывается несколько раз в одном кадре Unity — возвращаем true весь этот кадр
            return !held && releasedFrame == curFrame;
        }
    }

    [HarmonyPatch(typeof(Player), "GetButton", new Type[] { typeof(int) })]
    public static class Patch_Rewired_GetButton
    {
        private static void Postfix(int actionId, ref bool __result)
        {
            if (PauseManager.state == PauseManager.State.Paused) return;
            if (actionId == 2 || actionId == 3 || actionId == 4 || actionId == 6 || actionId == 7)
            {
                lock (Plugin.StateLock)
                {
                    bool botControl = (Plugin.State.Mode == BridgeMode.TRAIN && Plugin.State.EpisodeActive);
                    if (botControl && Level.Current != null && Level.Current.Started && !Level.Current.Ending)
                    {
                        __result = BotInputHelper.IsBotButtonHeld(actionId);
                        return;
                    }
                }
            }
            if (!Application.isFocused)
                __result = false;
        }
    }

    [HarmonyPatch(typeof(Player), "GetButtonDown", new Type[] { typeof(int) })]
    public static class Patch_Rewired_GetButtonDown
    {
        private static void Postfix(int actionId, ref bool __result)
        {
            if (PauseManager.state == PauseManager.State.Paused) return;
            lock (Plugin.StateLock)
            {
                bool botControl = (Plugin.State.Mode == BridgeMode.TRAIN && Plugin.State.EpisodeActive);
                if (botControl && Level.Current != null && Level.Current.Started && !Level.Current.Ending)
                {
                    if (actionId == 2 || actionId == 3 || actionId == 4 || actionId == 6 || actionId == 7)
                    {
                        __result = BotInputHelper.IsBotButtonDown(actionId);
                        return;
                    }
                    // Блокируем кнопку смены оружия/карточек (actionId 5), разрешаем только Esc (паузу)
                    if (actionId == 5)
                    {
                        __result = false;
                        return;
                    }
                }
            }
            if (!Application.isFocused)
                __result = false;
        }
    }

    [HarmonyPatch(typeof(Player), "GetButtonUp", new Type[] { typeof(int) })]
    public static class Patch_Rewired_GetButtonUp
    {
        private static void Postfix(int actionId, ref bool __result)
        {
            if (PauseManager.state == PauseManager.State.Paused) return;
            if (actionId == 2 || actionId == 3 || actionId == 4 || actionId == 6 || actionId == 7)
            {
                lock (Plugin.StateLock)
                {
                    bool botControl = (Plugin.State.Mode == BridgeMode.TRAIN && Plugin.State.EpisodeActive);
                    if (botControl && Level.Current != null && Level.Current.Started && !Level.Current.Ending)
                    {
                        __result = BotInputHelper.IsBotButtonUp(actionId);
                        return;
                    }
                }
            }
            if (!Application.isFocused)
                __result = false;
        }
    }
}
