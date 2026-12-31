// Text to 3D: an Editor window that sends a prompt to the job server on the GPU PC (server/app.py), shows the
// job's progress, then imports the finished model into Assets/Generated/<Name>/ as a prefab with a LODGroup
// (LOD0/1/2, each with its own textures) and convex MeshColliders from the collision hulls.
//
// The .glb files are imported by glTFast (a package dependency). Files are in metres, Y up, front facing +Z,
// pivot at the bottom centre, so the prefab drops onto the ground at real size.
using System;
using System.Collections.Generic;
using System.IO;
using System.Text;
using UnityEditor;
using UnityEngine;
using UnityEngine.Networking;

namespace T3D.Generator
{
    [Serializable] class Settings { public int pictures = 4; public int viewSteps = 50; public string detail = "standard"; }
    [Serializable] class JobRequest { public string prompt; public int polygons; public string kind; public bool auto = true; public Settings settings = new Settings(); }
    [Serializable] class Created { public string id; }
    [Serializable] class Lod { public string mesh; public int triangles; public int texture; }
    [Serializable] class Check { public string name; public bool ok; public string detail; }
    [Serializable] class Game { public Lod[] lods; public string collision; public int hulls; public float[] size; public Check[] checks; }
    [Serializable] class Model { public string id; public string name; public string prompt; public string thumb; public Game game; }
    [Serializable] class Job { public string id; public string status; public string stage; public float progress; public float left; public string detail; public Model model; }
    [Serializable] class ModelList { public Model[] items; }

    public class GeneratorWindow : EditorWindow
    {
        const string Root = "Assets/Generated";
        static readonly string[] Kinds = { "prop", "vehicle", "character" };
        static readonly int[] Budgets = { 20000, 80000, 30000 }; // LOD0 triangles, same as worker/stages/post.py

        string server, prompt = "", jobId, status = "", error;
        int kind;
        Job job;
        Model[] library = Array.Empty<Model>();
        Vector2 scroll;
        double nextPoll;
        UnityWebRequest pending;
        Action<UnityWebRequest> onDone;
        readonly Queue<(string url, string path)> downloads = new Queue<(string, string)>();
        Model importing;

        [MenuItem("Tools/Text to 3D")]
        static void Open() => GetWindow<GeneratorWindow>("Text to 3D");

        void OnEnable()
        {
            server = EditorPrefs.GetString("T3D.Server", "http://127.0.0.1:8020");
            jobId = SessionState.GetString("T3D.Job", "");
            EditorApplication.update += Tick;
        }

        void OnDisable() => EditorApplication.update -= Tick;

        void OnGUI()
        {
            EditorGUILayout.Space();
            EditorGUI.BeginChangeCheck();
            server = EditorGUILayout.TextField(new GUIContent("Server", "The job server on the GPU PC, usually through an SSH tunnel"), server);
            if (EditorGUI.EndChangeCheck()) EditorPrefs.SetString("T3D.Server", server.TrimEnd('/'));

            EditorGUILayout.LabelField("Describe one object");
            prompt = EditorGUILayout.TextArea(prompt, GUILayout.MinHeight(48));
            kind = EditorGUILayout.Popup(new GUIContent("Kind", "Sets the triangle budget of each detail level"), kind, new[] { "Prop", "Vehicle", "Character" });

            using (new EditorGUI.DisabledScope(string.IsNullOrWhiteSpace(prompt) || Busy))
                if (GUILayout.Button("Make it", GUILayout.Height(28))) Create();

            if (!string.IsNullOrEmpty(error)) EditorGUILayout.HelpBox(error, MessageType.Error);

            if (job != null && job.status != "done")
            {
                EditorGUILayout.Space();
                var r = EditorGUILayout.GetControlRect(false, 20);
                EditorGUI.ProgressBar(r, Mathf.Clamp01(job.progress), $"{Title(job.stage)}  {Mathf.RoundToInt(job.progress * 100)}%");
                EditorGUILayout.LabelField(job.detail ?? "", EditorStyles.wordWrappedLabel);
                EditorGUILayout.LabelField($"About {Mathf.Max(1, Mathf.RoundToInt(job.left / 60f))} min left", EditorStyles.miniLabel);
                if (GUILayout.Button("Cancel")) Cancel();
            }
            if (!string.IsNullOrEmpty(status)) EditorGUILayout.HelpBox(status, MessageType.Info);

            EditorGUILayout.Space();
            using (new EditorGUILayout.HorizontalScope())
            {
                EditorGUILayout.LabelField("Made on the server", EditorStyles.boldLabel);
                if (GUILayout.Button("Refresh", GUILayout.Width(70))) LoadLibrary();
            }
            scroll = EditorGUILayout.BeginScrollView(scroll);
            foreach (var m in library)
                using (new EditorGUILayout.HorizontalScope())
                {
                    EditorGUILayout.LabelField(m.name, m.game?.lods != null ? $"{m.game.lods[0].triangles:N0} triangles" : "");
                    using (new EditorGUI.DisabledScope(Busy || m.game?.lods == null))
                        if (GUILayout.Button("Import", GUILayout.Width(70))) Import(m);
                }
            EditorGUILayout.EndScrollView();
        }

        bool Busy => pending != null || downloads.Count > 0 || (job != null && job.status != "done");

        static string Title(string stage) => stage switch
        {
            "paint" => "Painting pictures", "cut" => "Cutting out", "pick" => "Picking", "views" => "Six views",
            "shape" => "Shape", "colour" => "Colour", "game" => "Game-ready", _ => stage
        };

        // ---- requests: one at a time, driven by EditorApplication.update ----
        void Send(UnityWebRequest req, Action<UnityWebRequest> done)
        {
            pending = req;
            onDone = done;
            req.SendWebRequest();
        }

        void Tick()
        {
            if (pending != null)
            {
                if (!pending.isDone) return;
                var req = pending;
                pending = null;
                if (req.result != UnityWebRequest.Result.Success && req.responseCode != 404)
                {
                    error = $"Can't reach {server}: {req.error}. Is the server running on the GPU PC, and the SSH tunnel open?";
                    downloads.Clear();
                    importing = null;
                    Repaint();
                }
                else
                {
                    error = null;
                    onDone(req);
                }
                req.Dispose();
                return;
            }
            if (downloads.Count > 0) { NextDownload(); return; }
            if (importing != null) { BuildPrefab(importing); importing = null; return; }
            if (!string.IsNullOrEmpty(jobId) && EditorApplication.timeSinceStartup > nextPoll)
            {
                nextPoll = EditorApplication.timeSinceStartup + 2;
                Send(UnityWebRequest.Get($"{server}/api/runs/{jobId}"), Polled);
            }
        }

        void Create()
        {
            var body = new JobRequest { prompt = prompt.Trim(), kind = Kinds[kind], polygons = Budgets[kind] };
            var req = new UnityWebRequest($"{server}/api/runs", "POST")
            {
                uploadHandler = new UploadHandlerRaw(Encoding.UTF8.GetBytes(JsonUtility.ToJson(body))),
                downloadHandler = new DownloadHandlerBuffer()
            };
            req.SetRequestHeader("Content-Type", "application/json");
            status = "";
            Send(req, r =>
            {
                if (r.responseCode != 200) { error = $"The server said no: {r.downloadHandler.text}"; return; }
                jobId = JsonUtility.FromJson<Created>(r.downloadHandler.text).id;
                SessionState.SetString("T3D.Job", jobId);
                job = new Job { status = "queued", stage = "paint", detail = "Waiting for its turn" };
            });
        }

        void Polled(UnityWebRequest r)
        {
            if (r.responseCode == 404) { Forget("The job was cancelled or failed on the server. Its log is in outputs/jobs on the GPU PC."); return; }
            job = JsonUtility.FromJson<Job>(r.downloadHandler.text);
            if (job.status == "done" && job.model != null)
            {
                var m = job.model;
                Forget(null);
                Import(m);
            }
            else if (job.status == "waiting")
                status = "The job is waiting for a picture to be picked. Pick one in the web app.";
            Repaint();
        }

        void Forget(string why)
        {
            jobId = "";
            job = null;
            SessionState.EraseString("T3D.Job");
            if (why != null) error = why;
        }

        void Cancel()
        {
            var id = jobId;
            Forget(null);
            Send(UnityWebRequest.Delete($"{server}/api/runs/{id}"), _ => status = "Cancelled.");
        }

        void LoadLibrary()
        {
            Send(UnityWebRequest.Get($"{server}/api/models"), r =>
            {
                // JsonUtility can't read a bare array: wrap it
                library = JsonUtility.FromJson<ModelList>("{\"items\":" + r.downloadHandler.text + "}").items ?? Array.Empty<Model>();
                Repaint();
            });
        }

        // ---- import: download the files, let glTFast import them, then put the prefab together ----
        static string Safe(string name)
        {
            var sb = new StringBuilder();
            foreach (var c in name) sb.Append(char.IsLetterOrDigit(c) ? c : '_');
            return sb.ToString().Trim('_');
        }

        static string Folder(Model m) => $"{Root}/{Safe(m.name)}_{m.id}";

        void Import(Model m)
        {
            var dir = Folder(m);
            Directory.CreateDirectory(dir);
            for (int i = 0; i < m.game.lods.Length; i++)
                downloads.Enqueue(($"{server}/{m.game.lods[i].mesh}", $"{dir}/{Safe(m.name)}_LOD{i}.glb"));
            downloads.Enqueue(($"{server}/{m.game.collision}", $"{dir}/{Safe(m.name)}_collision.glb"));
            importing = m;
            status = $"Downloading {m.name}…";
        }

        void NextDownload()
        {
            var (url, path) = downloads.Dequeue();
            var req = UnityWebRequest.Get(url);
            req.downloadHandler = new DownloadHandlerFile(path) { removeFileOnAbort = true };
            Send(req, _ => { });
        }

        void BuildPrefab(Model m)
        {
            var dir = Folder(m);
            var name = Safe(m.name);
            AssetDatabase.Refresh(); // glTFast imports the .glb files now
            var root = new GameObject(name);
            try
            {
                var levels = new List<LOD>();
                float[] heights = { 0.5f, 0.15f, 0.02f }; // screen height where each level hands over
                for (int i = 0; i < m.game.lods.Length; i++)
                {
                    var asset = AssetDatabase.LoadAssetAtPath<GameObject>($"{dir}/{name}_LOD{i}.glb");
                    if (asset == null) throw new Exception($"{name}_LOD{i}.glb did not import. Is glTFast installed?");
                    var child = (GameObject)PrefabUtility.InstantiatePrefab(asset, root.transform);
                    child.name = $"{name}_LOD{i}";
                    levels.Add(new LOD(heights[Mathf.Min(i, heights.Length - 1)], child.GetComponentsInChildren<Renderer>()));
                }
                root.AddComponent<LODGroup>().SetLODs(levels.ToArray());

                var hulls = AssetDatabase.LoadAssetAtPath<GameObject>($"{dir}/{name}_collision.glb");
                var col = new GameObject("Collision");
                col.transform.SetParent(root.transform, false);
                if (hulls != null)
                    foreach (var mf in hulls.GetComponentsInChildren<MeshFilter>())
                    {
                        var h = new GameObject(mf.name);
                        h.transform.SetParent(col.transform, false);
                        // the hull's place inside the file, relative to the file's root
                        h.transform.localPosition = hulls.transform.InverseTransformPoint(mf.transform.position);
                        h.transform.localRotation = Quaternion.Inverse(hulls.transform.rotation) * mf.transform.rotation;
                        h.transform.localScale = mf.transform.lossyScale;
                        var c = h.AddComponent<MeshCollider>();
                        c.sharedMesh = mf.sharedMesh;
                        c.convex = true; // each hull is convex and under 255 triangles
                    }
                var path = $"{dir}/{name}.prefab";
                var prefab = PrefabUtility.SaveAsPrefabAsset(root, path);
                EditorGUIUtility.PingObject(prefab);
                Selection.activeObject = prefab;
                var passed = 0;
                foreach (var ck in m.game.checks ?? Array.Empty<Check>()) if (ck.ok) passed++;
                status = $"{m.name} is in {path}: {m.game.lods.Length} detail levels, {m.game.hulls} colliders, " +
                         $"{passed} of {m.game.checks?.Length ?? 0} engine checks passed on the server.";
            }
            catch (Exception e) { error = e.Message; }
            finally { DestroyImmediate(root); }
            Repaint();
        }
    }
}
