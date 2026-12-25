using System;
using BepInEx;
using BepInEx.Logging;
using HarmonyLib;
using UnityEngine;

namespace CupheadRLBridge
{
    public enum BridgeMode { TRAIN = 0, EVAL = 1 }

    public class RLState
    {
        public BridgeMode Mode = BridgeMode.TRAIN;
        public float TargetTimeScale = 1.0f;
        public bool EpisodeActive = false;
        public bool EpisodeDone = false;
        public bool EpisodeWon = false;
        public bool ManualExit = false;
        public bool SpeedLocked1x = false;

        // Базовые честные HUD-статусы героя
        public int PlayerHp = 3;
        public float SuperMeter = 0f;
        public bool IsGrounded = true;
        public bool IsInLevel = false;
        public bool IsPaused = false;
        public float ActualTimeScale = 1.0f;
        public string SceneName = "";
        public string LevelMode = "Level"; // Level / Plane / Arcade

        // Боевая телеметрия для наград и оверлея (с 0.50с буфером задержки смены фазы)
        public float BossHpCurrent = 0f;
        public float BossHpMax = 1f;
        public float PhaseHpPercent = 100f;
        public int BossPhase = 1;
        public int RawBossPhase = 1;
        public float PhaseTransitionTimer = 0f;
        public int BossPhaseTotal = 1;
        public bool CombatActive = false;

        // Накопленные за тик события (сбрасываются после отправки в Python)
        public float PendingBossDamage = 0f;
        public float PendingMinionDamage = 0f;
        public int PendingDamageTaken = 0;
        public int PendingParries = 0;
        public bool PendingPhaseChange = false;

        // Текущие рычаги от Python (TRAIN)
        public int ActHorizontal = 0; // 0: None, 1: Left, 2: Right
        public int ActVertical = 0;   // 0: None, 1: Up, 2: Down
        public bool ActJump = false;
        public int ActSpecial = 0;    // 0: None, 1: Dash, 2: Lock, 3: EX/Super

        // Статистика для оверлея
        public int AttemptCount = 0;
        public float EpisodeReward = 0f;
        public float BestReward = 0f;
        public float EpisodeTimer = 0f;
    }

    [BepInPlugin("com.flackboy.cupheadrl", "Cuphead RL Bridge", "1.0.0")]
    public class Plugin : BaseUnityPlugin
    {
        public static Plugin Instance { get; private set; }
        public static ManualLogSource Log { get; private set; }
        public static readonly RLState State = new RLState();
        public static readonly object StateLock = new object();

        private Harmony _harmony;
        private BridgeServer _server;

        private void Awake()
        {
            Instance = this;
            Log = Logger;

            Application.runInBackground = true;
            QualitySettings.vSyncCount = 0;
            Application.targetFrameRate = 60;

            _harmony = new Harmony("com.flackboy.cupheadrl");
            _harmony.PatchAll();

            _server = new BridgeServer(5000);
            _server.Start();

            gameObject.AddComponent<InGameOverlay>();
            gameObject.AddComponent<FrameCaptureWorker>();

            Log.LogInfo("CupheadRLBridge v1.0.0 успешно загружен!");
        }

        private void Update()
        {
            if (Input.GetKeyDown(KeyCode.F8))
            {
                lock (StateLock)
                {
                    State.SpeedLocked1x = !State.SpeedLocked1x;
                }
            }

            bool paused = (PauseManager.state == PauseManager.State.Paused);
            bool inLevel = (Level.Current != null);

            bool combatActive = (Level.Current != null && Level.Current.IntroComplete && !Level.Current.Ending);

            lock (StateLock)
            {
                State.IsPaused = paused;
                State.IsInLevel = inLevel;
                State.CombatActive = combatActive;

                if (State.Mode == BridgeMode.TRAIN && !paused)
                {
                    float desiredScale = State.SpeedLocked1x ? 1.0f : State.TargetTimeScale;
                    if (Math.Abs(Time.timeScale - desiredScale) > 0.01f)
                        Time.timeScale = desiredScale;
                    if (State.EpisodeActive && Level.Current == null)
                        State.EpisodeTimer += Time.unscaledDeltaTime * Time.timeScale;
                }
                else if (State.Mode == BridgeMode.EVAL)
                {
                    if (Math.Abs(Time.timeScale - 1.0f) > 0.01f)
                        Time.timeScale = 1.0f;
                }

                State.ActualTimeScale = Time.timeScale;
            }
        }

        private void OnDestroy()
        {
            _server?.Stop();
            _harmony?.UnpatchSelf();
        }
    }
}
