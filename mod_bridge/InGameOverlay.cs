using System;
using System.Runtime.InteropServices;
using UnityEngine;

namespace CupheadRLBridge
{
    public class InGameOverlay : MonoBehaviour
    {
        private GUIStyle _boxStyle;
        private GUIStyle _textStyle;
        private GUIStyle _btnOffStyle;
        private GUIStyle _btnOnStyle;
        private Texture2D _bgTex;
        private Texture2D _offTex;
        private Texture2D _onTex;

        [DllImport("user32.dll")]
        private static extern IntPtr GetActiveWindow();

        [DllImport("user32.dll")]
        private static extern int GetWindowLong(IntPtr hWnd, int nIndex);

        [DllImport("user32.dll")]
        private static extern int SetWindowLong(IntPtr hWnd, int nIndex, int dwNewLong);

        private const int GWL_STYLE = -16;
        private const int WS_THICKFRAME = 0x00040000;
        private const int WS_MAXIMIZEBOX = 0x00010000;

        private IntPtr _hwnd = IntPtr.Zero;
        private int _lastW;
        private int _lastH;

        private void Start()
        {
            _hwnd = GetActiveWindow();
            if (_hwnd != IntPtr.Zero && !Screen.fullScreen)
            {
                int style = GetWindowLong(_hwnd, GWL_STYLE);
                SetWindowLong(_hwnd, GWL_STYLE, style | WS_THICKFRAME | WS_MAXIMIZEBOX);
            }
            _lastW = Screen.width;
            _lastH = Screen.height;
        }

        private void Update()
        {
            if (Screen.fullScreen) return;
            if (Screen.width != _lastW || Screen.height != _lastH)
            {
                int targetH = Mathf.Max(360, Mathf.RoundToInt(Screen.width * 9f / 16f));
                if (Mathf.Abs(Screen.height - targetH) > 2)
                {
                    Screen.SetResolution(Screen.width, targetH, false);
                }
                _lastW = Screen.width;
                _lastH = targetH;
            }
        }

        private void InitStyles()
        {
            if (_boxStyle != null) return;

            _bgTex = MakeTex(new Color(0.06f, 0.07f, 0.09f, 0.78f));
            _offTex = MakeTex(new Color(0.22f, 0.24f, 0.28f, 0.85f));
            _onTex = MakeTex(new Color(0.18f, 0.82f, 0.36f, 0.95f));

            _boxStyle = new GUIStyle(GUI.skin.box);
            _boxStyle.normal.background = _bgTex;

            _textStyle = new GUIStyle(GUI.skin.label);
            _textStyle.fontSize = 14;
            _textStyle.fontStyle = FontStyle.Bold;
            _textStyle.normal.textColor = Color.white;

            _btnOffStyle = new GUIStyle(GUI.skin.box);
            _btnOffStyle.normal.background = _offTex;
            _btnOffStyle.alignment = TextAnchor.MiddleCenter;
            _btnOffStyle.fontSize = 11;
            _btnOffStyle.normal.textColor = new Color(0.75f, 0.78f, 0.82f);

            _btnOnStyle = new GUIStyle(GUI.skin.box);
            _btnOnStyle.normal.background = _onTex;
            _btnOnStyle.alignment = TextAnchor.MiddleCenter;
            _btnOnStyle.fontSize = 11;
            _btnOnStyle.fontStyle = FontStyle.Bold;
            _btnOnStyle.normal.textColor = Color.black;
        }

        private static Texture2D MakeTex(Color col)
        {
            Texture2D tex = new Texture2D(1, 1);
            tex.SetPixel(0, 0, col);
            tex.Apply();
            return tex;
        }

        private void OnGUI()
        {
            if (Event.current.type != EventType.Repaint) return;
            InitStyles();

            int attempt, hp, phase, phaseTotal, actH, actV, actSpec;
            float timer, reward, best, bossHp, bossMax, speed;
            bool actJump, active;
            string mode, scene;

            lock (Plugin.StateLock)
            {
                attempt = Plugin.State.AttemptCount;
                timer = Plugin.State.EpisodeTimer;
                reward = Plugin.State.EpisodeReward;
                best = Plugin.State.BestReward;
                bossHp = Plugin.State.BossHpCurrent;
                bossMax = Plugin.State.BossHpMax;
                phase = Plugin.State.BossPhase;
                phaseTotal = Plugin.State.BossPhaseTotal;
                hp = Plugin.State.PlayerHp;
                actH = Plugin.State.ActHorizontal;
                actV = Plugin.State.ActVertical;
                actJump = Plugin.State.ActJump;
                actSpec = Plugin.State.ActSpecial;
                speed = Time.timeScale;
                mode = Plugin.State.Mode.ToString();
                scene = Plugin.State.SceneName;
                active = Plugin.State.EpisodeActive;
            }

            float bossPct = bossMax > 0f ? (bossHp / bossMax) * 100f : 0f;

            // Левая верхняя инфо-плашка
            GUI.Box(new Rect(14, 14, 310, 112), GUIContent.none, _boxStyle);
            string lockTag = Plugin.State.SpeedLocked1x ? " [F8: 1x]" : " [F8: Auto]";
            GUI.Label(new Rect(24, 20, 290, 22), $"CUPHEAD RL [{mode}] | {speed:F1}x{lockTag}", _textStyle);
            GUI.Label(new Rect(24, 42, 290, 22), $"Attempt #{attempt} | Time: {timer:F1}s | HP: {hp}", _textStyle);
            GUI.Label(new Rect(24, 64, 290, 22), $"Boss: {bossPct:F1}% | Phase {phase}/{phaseTotal}", _textStyle);
            GUI.Label(new Rect(24, 86, 290, 22), $"Reward: {reward:F2} (Best: {best:F2})", _textStyle);

            DrawInputViewer(Screen.width - 235, 14, actH, actV, actJump, actSpec, active);
        }
        private void DrawInputViewer(float x, float y, int h, int v, bool jump, int spec, bool fire)
        {
            GUI.Box(new Rect(x, y, 220, 105), GUIContent.none, _boxStyle);

            // Крестовина (D-Pad) слева
            DrawBtn(new Rect(x + 38, y + 14, 26, 24), "U", v == 1);
            DrawBtn(new Rect(x + 38, y + 66, 26, 24), "D", v == 2);
            DrawBtn(new Rect(x + 10, y + 40, 26, 24), "L", h == 1);
            DrawBtn(new Rect(x + 66, y + 40, 26, 24), "R", h == 2);

            // Кнопки действий справа
            DrawBtn(new Rect(x + 108, y + 16, 48, 24), "FIRE", fire);
            DrawBtn(new Rect(x + 162, y + 16, 48, 24), "LOCK", spec == 2);

            DrawBtn(new Rect(x + 108, y + 46, 48, 24), "JUMP", jump);
            DrawBtn(new Rect(x + 162, y + 46, 48, 24), "DASH", spec == 1);

            DrawBtn(new Rect(x + 108, y + 74, 102, 22), "EX / SUPER", spec == 3);
        }

        private void DrawBtn(Rect rect, string label, bool pressed)
        {
            GUI.Box(rect, label, pressed ? _btnOnStyle : _btnOffStyle);
        }

        private void OnDestroy()
        {
            if (_bgTex != null) Destroy(_bgTex);
            if (_offTex != null) Destroy(_offTex);
            if (_onTex != null) Destroy(_onTex);
        }
    }
}
