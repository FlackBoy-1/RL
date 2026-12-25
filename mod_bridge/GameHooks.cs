using System;
using HarmonyLib;
using UnityEngine;

namespace CupheadRLBridge
{
    public static class GameControl
    {
        internal static float LastRestartRealtime = -10f;
        internal static float EpisodeDoneSinceRealtime = -1f;

        private static void ResetPendingStateLocked()
        {
            Patch_Timeline_DealDamage.LastTimelineDamage = 0f;
            Plugin.State.PendingBossDamage = 0f;
            Plugin.State.PendingMinionDamage = 0f;
            Plugin.State.PendingDamageTaken = 0;
            Plugin.State.PendingParries = 0;
            Plugin.State.PendingPhaseChange = false;
            Plugin.State.RawBossPhase = 1;
            Plugin.State.PhaseTransitionTimer = 0f;
            Plugin.State.BossHpCurrent = 0f;
            Plugin.State.BossHpMax = 1f;
            Plugin.State.PhaseHpPercent = 100f;
            Plugin.State.EpisodeReward = 0f;
        }

        public static void RestartEpisode()
        {
            lock (Plugin.StateLock)
            {
                if (Plugin.State.Mode != BridgeMode.TRAIN) return;
                Plugin.State.EpisodeDone = false;
                Plugin.State.EpisodeWon = false;
                Plugin.State.EpisodeActive = false;
                Plugin.State.ManualExit = false;
                Plugin.State.PlayerHp = 3;
                Plugin.State.BossPhase = 1;
                Plugin.State.EpisodeTimer = 0f;
                Plugin.State.AttemptCount++;
                ResetPendingStateLocked();
            }
            LastRestartRealtime = Time.realtimeSinceStartup;
            EpisodeDoneSinceRealtime = -1f;
            Time.timeScale = 1f;
            if (Level.Current != null)
                SceneLoader.LoadLevel(Level.Current.CurrentLevel, SceneLoader.Transition.Fade, SceneLoader.Icon.None, null);
            else
                SceneLoader.ReloadLevel();
        }

        public static bool TeleportToBoss(string bossName)
        {
            lock (Plugin.StateLock)
            {
                if (Plugin.State.Mode != BridgeMode.TRAIN) return false;
                Plugin.State.EpisodeDone = false;
                Plugin.State.EpisodeWon = false;
                Plugin.State.ManualExit = false;
                Plugin.State.PlayerHp = 3;
                Plugin.State.BossPhase = 1;
                Plugin.State.EpisodeTimer = 0f;
                Plugin.State.AttemptCount++;
                ResetPendingStateLocked();
            }
            try
            {
                Levels target = (Levels)Enum.Parse(typeof(Levels), bossName, true);
                if (Level.Current != null && Level.Current.CurrentLevel == target && !Level.Current.Ending)
                {
                    AbstractPlayerController p1 = PlayerManager.GetPlayer(PlayerId.PlayerOne);
                    if (p1 != null && p1.stats != null && p1.stats.Health >= 3 && (Level.Current.timeline == null || Level.Current.timeline.damage <= 1f))
                    {
                        lock (Plugin.StateLock) { Plugin.State.EpisodeActive = true; }
                        return true;
                    }
                }
                lock (Plugin.StateLock) { Plugin.State.EpisodeActive = false; }
                SceneLoader.LoadLevel(target, SceneLoader.Transition.Fade, SceneLoader.Icon.None, null);
                return true;
            }
            catch (Exception ex)
            {
                Plugin.Log.LogWarning("Неизвестное имя босса для телепортации: " + bossName + " | " + ex.Message);
                return false;
            }
        }
    }

    [HarmonyPatch(typeof(Level.Timeline), "DealDamage")]
    public static class Patch_Timeline_DealDamage
    {
        internal static float LastTimelineDamage;

        private static void Postfix(Level.Timeline __instance, float damage)
        {
            if (damage <= 0f) return;
            lock (Plugin.StateLock)
            {
                LastTimelineDamage += damage;
                Plugin.State.PendingBossDamage += damage;
                Plugin.State.BossHpMax = Mathf.Max(1f, __instance.health);
                Plugin.State.BossHpCurrent = Mathf.Max(0f, __instance.health - __instance.damage);

                int totalPhases = (__instance.events != null ? __instance.events.Count : 0) + 1;
                Plugin.State.BossPhaseTotal = totalPhases;

                float hpRatio = Plugin.State.BossHpCurrent / Plugin.State.BossHpMax;
                int currentPhase = 1;
                float phaseTop = 1.0f;
                float phaseBottom = 0.0f;

                if (__instance.events != null && __instance.events.Count > 0)
                {
                    for (int i = 0; i < __instance.events.Count; i++)
                    {
                        float thresh = __instance.events[i].percentage;
                        if (hpRatio <= thresh)
                        {
                            currentPhase++;
                            if (thresh < phaseTop) phaseTop = thresh;
                        }
                        else if (thresh > phaseBottom)
                        {
                            phaseBottom = thresh;
                        }
                    }
                }

                if (currentPhase > Plugin.State.RawBossPhase)
                {
                    Plugin.State.RawBossPhase = currentPhase;
                    Plugin.State.PhaseTransitionTimer = 0f;
                }

                if (Plugin.State.RawBossPhase > Plugin.State.BossPhase)
                {
                    Plugin.State.PhaseHpPercent = 0f;
                }
                else
                {
                    float phaseSpan = Mathf.Max(0.001f, phaseTop - phaseBottom);
                    Plugin.State.PhaseHpPercent = Mathf.Clamp(((hpRatio - phaseBottom) / phaseSpan) * 100f, 0f, 100f);
                }
            }
        }
    }

    [HarmonyPatch(typeof(PlayerStatsManager), "OnDealDamage")]
    public static class Patch_Player_OnDealDamage
    {
        private static void Postfix(float damage)
        {
            if (damage <= 0f) return;
            lock (Plugin.StateLock)
            {
                float bossMatched = Mathf.Min(damage, Patch_Timeline_DealDamage.LastTimelineDamage);
                Patch_Timeline_DealDamage.LastTimelineDamage = Mathf.Max(0f, Patch_Timeline_DealDamage.LastTimelineDamage - bossMatched);
                float extraMinionDmg = damage - bossMatched;
                if (extraMinionDmg > 0.001f)
                    Plugin.State.PendingMinionDamage += extraMinionDmg;
            }
        }
    }
    [HarmonyPatch(typeof(PlayerStatsManager), "TakeDamage")]
    public static class Patch_Player_TakeDamage
    {
        private static void Prefix(PlayerStatsManager __instance, out int __state)
        {
            __state = __instance.Health;
        }

        private static void Postfix(PlayerStatsManager __instance, int __state)
        {
            int lost = __state - __instance.Health;
            if (lost > 0)
            {
                lock (Plugin.StateLock)
                {
                    Plugin.State.PendingDamageTaken += lost;
                    Plugin.State.PlayerHp = __instance.Health;
                    if (__instance.Health <= 0)
                    {
                        if (Plugin.State.RawBossPhase > Plugin.State.BossPhase)
                            Plugin.State.BossPhase = Plugin.State.RawBossPhase;
                        Plugin.State.EpisodeDone = true;
                        Plugin.State.EpisodeWon = false;
                        Plugin.State.EpisodeActive = false;
                    }
                }
            }
        }
    }

    [HarmonyPatch(typeof(PlayerStatsManager), "OnParry")]
    public static class Patch_Player_OnParry
    {
        private static void Postfix()
        {
            lock (Plugin.StateLock)
            {
                Plugin.State.PendingParries += 1;
            }
        }
    }

    [HarmonyPatch(typeof(LevelPlayerMotor), "FixedUpdate")]
    public static class Patch_Motor_FixedUpdate
    {
        private static void Postfix(LevelPlayerMotor __instance)
        {
            Level lvl = Level.Current;
            if (lvl == null)
            {
                lock (Plugin.StateLock)
                {
                    Plugin.State.IsInLevel = false;
                    if (Plugin.State.EpisodeActive && !Plugin.State.EpisodeDone)
                        Plugin.State.ManualExit = true;
                    Plugin.State.EpisodeActive = false;
                }
                return;
            }

            PlayerStatsManager stats = __instance.player != null ? __instance.player.stats : null;
            lock (Plugin.StateLock)
            {
                Plugin.State.IsInLevel = true;
                Plugin.State.IsGrounded = __instance.Grounded;
                Plugin.State.SceneName = lvl.CurrentLevel.ToString();
                Plugin.State.LevelMode = lvl.playerMode.ToString();
                Plugin.State.EpisodeActive = lvl.Started && !lvl.Ending;
                if (lvl.LevelTime > 0f)
                    Plugin.State.EpisodeTimer = lvl.LevelTime;

                if (stats != null)
                {
                    Plugin.State.PlayerHp = stats.Health;
                    Plugin.State.SuperMeter = stats.SuperMeter;
                }

                if (lvl.timeline != null && lvl.timeline.health > 0f)
                {
                    Plugin.State.BossHpMax = lvl.timeline.health;
                    Plugin.State.BossHpCurrent = Mathf.Max(0f, lvl.timeline.health - lvl.timeline.damage);

                    int totalPhases = (lvl.timeline.events != null ? lvl.timeline.events.Count : 0) + 1;
                    Plugin.State.BossPhaseTotal = totalPhases;
                    float hpRatio = Plugin.State.BossHpCurrent / Plugin.State.BossHpMax;
                    int currentPhase = 1;
                    float phaseTop = 1.0f;
                    float phaseBottom = 0.0f;
                    if (lvl.timeline.events != null && lvl.timeline.events.Count > 0)
                    {
                        for (int i = 0; i < lvl.timeline.events.Count; i++)
                        {
                            float thresh = lvl.timeline.events[i].percentage;
                            if (hpRatio <= thresh)
                            {
                                currentPhase++;
                                if (thresh < phaseTop) phaseTop = thresh;
                            }
                            else if (thresh > phaseBottom)
                            {
                                phaseBottom = thresh;
                            }
                        }
                    }
                    if (currentPhase > Plugin.State.RawBossPhase)
                    {
                        Plugin.State.RawBossPhase = currentPhase;
                        Plugin.State.PhaseTransitionTimer = 0f;
                    }

                    if (Plugin.State.RawBossPhase > Plugin.State.BossPhase)
                    {
                        Plugin.State.PhaseHpPercent = 0f;
                        Plugin.State.PhaseTransitionTimer += Time.fixedDeltaTime;
                        if (Plugin.State.PhaseTransitionTimer >= 1.0f)
                        {
                            Plugin.State.BossPhase = Plugin.State.RawBossPhase;
                            Plugin.State.PendingPhaseChange = true;
                            Plugin.State.PhaseTransitionTimer = 0f;
                            float phaseSpan = Mathf.Max(0.001f, phaseTop - phaseBottom);
                            Plugin.State.PhaseHpPercent = Mathf.Clamp(((hpRatio - phaseBottom) / phaseSpan) * 100f, 0f, 100f);
                        }
                    }
                    else
                    {
                        float phaseSpan = Mathf.Max(0.001f, phaseTop - phaseBottom);
                        Plugin.State.PhaseHpPercent = Mathf.Clamp(((hpRatio - phaseBottom) / phaseSpan) * 100f, 0f, 100f);
                    }
                }

                // Защита от ложного срабатывания в первые 0.8с загрузки/анимации входа на арену
                if (lvl.Started && Plugin.State.EpisodeTimer > 0.8f)
                {
                    bool isDead = (stats != null && stats.Health <= 0);
                    if (lvl.Ending || isDead)
                    {
                        if (Plugin.State.RawBossPhase > Plugin.State.BossPhase)
                        {
                            Plugin.State.BossPhase = Plugin.State.RawBossPhase;
                            Plugin.State.PendingPhaseChange = true;
                        }
                        if (!Plugin.State.EpisodeDone)
                            GameControl.EpisodeDoneSinceRealtime = Time.realtimeSinceStartup;
                        Plugin.State.EpisodeDone = true;
                        Plugin.State.EpisodeWon = Level.Won;
                        Plugin.State.EpisodeActive = false;
                    }
                }

                // Страховка: если EpisodeDone висит > 4.5с и загрузка ещё не пошла — повторяем рестарт
                float rt = Time.realtimeSinceStartup;
                if (Plugin.State.Mode == BridgeMode.TRAIN
                    && Plugin.State.EpisodeDone
                    && GameControl.EpisodeDoneSinceRealtime > 0f
                    && (rt - GameControl.EpisodeDoneSinceRealtime) > 4.5f
                    && (rt - GameControl.LastRestartRealtime) > 2.5f
                    && !SceneLoader.CurrentlyLoading)
                {
                    GameControl.LastRestartRealtime = rt;
                    MainThreadDispatcher.Enqueue(() => GameControl.RestartEpisode());
                }
            }
        }
    }
}