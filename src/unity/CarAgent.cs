using System;
using System.Globalization;
using System.IO;
using System.Net;
using System.Net.Sockets;
using System.Text;
using System.Threading;
using UnityEngine;

public class CarAgent : MonoBehaviour
{
    [Header("Car Movement")]
    public float moveSpeed = 2.0f;
    public float turnSpeed = 80.0f;
    public Camera agentCamera;

    // [เพิ่ม] ตัวแปรตั้งค่า Raycast ที่ขาดไป
    [Header("Raycast Settings")]
    public float maxRayDistance = 3.0f;
    public float rayAngle = 45.0f;
    [Tooltip("Vertical offset from car center so ray hits Line trigger colliders (Y=-0.25..-0.15 when car rests at Y=-0.135).")]
    public float rayOriginYOffset = -0.06f;
    public LayerMask trackBoundaryMask;

    [Header("Training Step")]
    [Tooltip("Physics (FixedUpdate) steps simulated for every action received from Python.")]
    [Min(1)] public int fixedStepsPerAction = 5;
    public int port = 9091;

    [Header("Dynamics Randomization Support")]
    [Tooltip("Max |steering| accepted from Python (>1.0 allows Dynamics DR turn-gain scaling >100%).")]
    public float maxSteeringMagnitude = 1.5f;

    [Header("Route order - drag checkpoint colliders here in driving order")]
    public Collider[] checkpointOrder;
    [Tooltip("ติ๊กถูกเมื่อวิ่งย้อนทิศสนาม (S1R / S2R)")]
    public bool reverseRoute = false;
    [Tooltip("ติ๊กถูกถ้า Element สุดท้ายคือเส้นชัยตรงจุดสตาร์ต (ย้อน: N-2..0 -> Finish) | เอาติ๊กออกถ้าย้อนทั้งหมด (N-1..0)")]
    public bool keepLastAsFinish = true;

    [Header("Multi-Condition Randomization (M5 PPO Training)")]
    [Tooltip("ติ๊กเปิดตอนเทรน PPO เพื่อสุ่ม 4 เงื่อนไข (S1F/S1R/S2F/S2R) อัตโนมัติทุกครั้งที่ RESET | เอาติ๊กออกตอนวัดผลทีละเงื่อนไขด้วย eval_unity.py")]
    public bool randomizeConditionOnReset = false;
    [Tooltip("ลาก GameObject กลุ่มสิ่งกีดขวาง (เช่น Obstacle) มาใส่ เพื่อเปิด/ปิดอัตโนมัติ (S1=ปิด, S2=เปิด)")]
    public GameObject obstacleGroup;
    [Tooltip("(Optional) จุดสตาร์ตสำหรับทิศ Reverse (S1R/S2R) — ถ้าเว้นว่าง จะใช้จุดสตาร์ตเดิมแล้วหมุน 180 องศาอัตโนมัติ")]
    public Transform reverseStartPoint;

    [Header("Start Pose Randomization (N=30 Eval & RL Robustness)")]
    [Tooltip("สุ่มตำแหน่งและมุมเริ่มต้นเล็กน้อยทุกครั้งที่ RESET เพื่อจำลองการวางรถด้วยมือบนสนามจริง")]
    public bool randomizeStart = true;
    [Tooltip("เลื่อนซ้าย-ขวา +/- (หน่วย Unity) วัดตามทิศของจุดเริ่ม")]
    public float startLateralRange = 0.08f;
    [Tooltip("เลื่อนหน้า-หลัง +/- (หน่วย Unity)")]
    public float startForwardRange = 0.05f;
    [Tooltip("หมุนซ้าย-ขวา +/- (องศา)")]
    public float startYawRange = 5.0f;
    [Tooltip("ตั้ง >= 0 เพื่อให้ชุดจุดเริ่มซ้ำเดิมทุกครั้งที่ Python เชื่อมต่อใหม่ (เทียบโมเดลยุติธรรม) | -1 = สุ่มใหม่ทุกครั้ง")]
    public int randomSeed = 42;

    // Must match OBS_WIDTH / OBS_HEIGHT in unity_env.py
    private const int FrameWidth = 120;
    private const int FrameHeight = 100;
    private const int JpegQuality = 85;

    // Status codes (must match unity_env.py)
    private const int STATUS_SAFE = 0;
    private const int STATUS_CRASH = 1;        // Obstacle collision
    private const int STATUS_CHECKPOINT = 2;
    private const int STATUS_LAP_COMPLETE = 3;
    private const int STATUS_OFFTRACK = 4;     // Off-track / fell off map

    private Rigidbody rb;
    private BoxCollider carCollider;
    private Vector3 startPosition;
    private Quaternion startRotation;

    // --- State touched ONLY by the main thread -------------------------------
    private int pendingStatus = STATUS_SAFE;   // events accumulated during the current step
    private int nextCheckpointIndex = 0;
    private int fixedCount = 0;
    private bool episodeOver = false;          // crash / lap complete: car frozen until RESET
    private double simTime = 0.0;              // simulated seconds elapsed since RESET
    private double prevFixedTime = 0.0;
    private Vector3 prevFixedPos = Vector3.zero;
    private Vector3 lastFixedMovement = Vector3.zero;
    private System.Random startRng;
    private System.Random conditionRng;
    private readonly int[] conditionBag = { 0, 1, 2, 3 }; // 0=S1F, 1=S1R, 2=S2F, 3=S2R
    private int conditionBagIndex = 4;                    // reshuffle on first draw
    private int episodeCounter = 0;

    // --- Shared between socket thread and main thread ------------------------
    private volatile int reportedStatus = STATUS_SAFE;   // snapshot sent to Python
    private volatile float reportedSimTime = 0f;         // exact sim time (s) sent to Python
    private volatile bool reseedRngRequested = false;
    private volatile bool resetRequested = false;
    private volatile bool resetComplete = false;
    private volatile bool stepRequested = false;
    private volatile bool stepReady = false;
    private volatile float targetSteering = 0f;
    private volatile float targetThrottle = 0f;

    // ตัวแปรเก็บระยะ Raycast ล่าสุด
    private float currentDistLeft = 0f;
    private float currentDistRight = 0f;

    private TcpListener server;
    private TcpClient client;
    private Thread serverThread;
    private volatile bool isRunning = false;

    private RenderTexture renderTexture;
    private Texture2D texture2D;
    private byte[] latestFrameBytes;
    private readonly object frameLock = new object();

    void Start()
    {
        // Keep simulating when the Unity window is not focused (otherwise Python times out).
        UnityEngine.Application.runInBackground = true;

        rb = GetComponent<Rigidbody>();
        carCollider = GetComponent<BoxCollider>();
        startPosition = transform.position;
        startRotation = transform.rotation;
        InitStartRng();

        renderTexture = new RenderTexture(FrameWidth, FrameHeight, 24);
        renderTexture.Create();
        texture2D = new Texture2D(FrameWidth, FrameHeight, TextureFormat.RGB24, false);

        if (agentCamera == null)
            UnityEngine.Debug.LogError("[CarAgent] Assign Agent Camera in the Inspector.");
        else
            agentCamera.targetTexture = renderTexture;

        isRunning = true;
        serverThread = new Thread(RunServer) { IsBackground = true };
        serverThread.Start();

        UnityEngine.Debug.Log("[CarAgent] Server running on port " + port + ".");
        if (checkpointOrder != null && checkpointOrder.Length > 0)
        {
            Collider firstCp = GetExpectedCheckpoint(0);
            Collider lastCp = GetExpectedCheckpoint(checkpointOrder.Length - 1);
            UnityEngine.Debug.Log(
                $"[CarAgent] Route={(reverseRoute ? "REVERSE" : "FORWARD")} " +
                $"(count={checkpointOrder.Length}, first={firstCp?.gameObject.name}, finish={lastCp?.gameObject.name})"
            );
        }

        if (randomizeConditionOnReset)
        {
            UnityEngine.Debug.Log(
                "[CarAgent] Multi-Condition Randomization ENABLED (balanced random S1F / S1R / S2F / S2R on each RESET)."
            );
            if (obstacleGroup == null)
            {
                UnityEngine.Debug.LogWarning(
                    "[CarAgent] obstacleGroup is not assigned in the Inspector! S1/S2 obstacle toggling will be skipped."
                );
            }
            if (checkpointOrder != null && checkpointOrder.Length > 0 && checkpointOrder[0] != null)
            {
                Vector3 toFirstCp = checkpointOrder[0].transform.position - startPosition;
                toFirstCp.y = 0f;
                if (toFirstCp.sqrMagnitude > 0.01f &&
                    Vector3.Dot(startRotation * Vector3.forward, toFirstCp.normalized) < 0f)
                {
                    UnityEngine.Debug.LogWarning(
                        "[CarAgent] CarAgent in the Scene appears to face away from checkpointOrder[0]. " +
                        "For randomizeConditionOnReset, place CarAgent facing Forward (toward cp1) in the Scene."
                    );
                }
            }
        }
    }

    void Update()
    {
        // RESET arrives on the socket thread, but Unity objects must change on the main thread.
        if (resetRequested)
        {
            ResetCar();
            Physics.SyncTransforms();   // make sure the camera renders the new pose
            CaptureCameraFrame();
            UpdateRaycasts();           // [เพิ่ม] สั่งยิง Raycast ตอน Reset ทันที
            reportedStatus = STATUS_SAFE;
            reportedSimTime = 0f;
            resetRequested = false;
            resetComplete = true;
            return;
        }

        // Report a fall as off-track.
        if (transform.position.y < -1.0f)
            SetStatus(STATUS_OFFTRACK);

        // The requested number of physics steps is done: grab a fresh frame and answer Python.
        if (stepRequested && fixedCount >= fixedStepsPerAction)
        {
            CaptureCameraFrame();
            UpdateRaycasts();           // [เพิ่ม] สั่งยิง Raycast ตอนทำงานครบสเตป
            reportedStatus = pendingStatus;
            reportedSimTime = (float)simTime;
            pendingStatus = STATUS_SAFE;
            fixedCount = 0;
            stepRequested = false;
            stepReady = true;
        }
    }

    void FixedUpdate()
    {
        if (rb == null)
            return;

        // Idle: no step in progress (Python is thinking / optimising). Keep the car still.
        if (!stepRequested || fixedCount >= fixedStepsPerAction)
        {
            if (!rb.isKinematic)
            {
                rb.linearVelocity = Vector3.zero;
                rb.angularVelocity = Vector3.zero;
            }
            return;
        }

        fixedCount++;

        // After a crash / lap the car stays frozen until Python sends RESET.
        if (episodeOver)
            return;

        Vector3 movement = rb.rotation * Vector3.forward
            * targetThrottle * moveSpeed * Time.fixedDeltaTime;
        Quaternion rotation = rb.rotation * Quaternion.Euler(
            0f,
            targetSteering * turnSpeed * Time.fixedDeltaTime,
            0f
        );

        prevFixedTime = simTime;
        prevFixedPos = rb.position;
        lastFixedMovement = movement;
        simTime += Time.fixedDeltaTime;

        rb.MovePosition(rb.position + movement);
        rb.MoveRotation(rotation);
    }

    // ยิง Raycast วัดระยะห่างขอบสนามซ้าย-ขวา
    private void UpdateRaycasts()
    {
        Vector3 origin = transform.position + Vector3.up * rayOriginYOffset;
        Vector3 leftDir = Quaternion.Euler(0f, -rayAngle, 0f) * transform.forward;
        Vector3 rightDir = Quaternion.Euler(0f, rayAngle, 0f) * transform.forward;

        // ตรวจจับด้านซ้าย (ระบุ QueryTriggerInteraction.Collide เพื่อให้ชนขอบสนามที่เป็น Trigger เสมอ)
        if (Physics.Raycast(origin, leftDir, out RaycastHit hitLeft, maxRayDistance, trackBoundaryMask, QueryTriggerInteraction.Collide))
            currentDistLeft = hitLeft.distance;
        else
            currentDistLeft = maxRayDistance;

        // ตรวจจับด้านขวา
        if (Physics.Raycast(origin, rightDir, out RaycastHit hitRight, maxRayDistance, trackBoundaryMask, QueryTriggerInteraction.Collide))
            currentDistRight = hitRight.distance;
        else
            currentDistRight = maxRayDistance;

        // วาดเส้น Debug ในหน้าต่าง Scene เพื่อมองเห็นทิศทาง Raycast
        UnityEngine.Debug.DrawRay(origin, leftDir * currentDistLeft, Color.green);
        UnityEngine.Debug.DrawRay(origin, rightDir * currentDistRight, Color.red);
    }

    void OnCollisionEnter(Collision collision)
    {
        if (collision.gameObject.CompareTag("Obstacle"))
            SetStatus(STATUS_CRASH);
        else if (collision.gameObject.CompareTag("OffTrack"))
            SetStatus(STATUS_OFFTRACK);
    }

    void OnTriggerEnter(Collider other)
    {
        if (episodeOver)
            return;

        if (other.CompareTag("Obstacle"))
        {
            SetStatus(STATUS_CRASH);
            return;
        }

        if (other.CompareTag("OffTrack"))
        {
            SetStatus(STATUS_OFFTRACK);
            return;
        }

        if (!other.CompareTag("Checkpoint") || checkpointOrder == null ||
            checkpointOrder.Length == 0)
        {
            return;
        }

        // Only the expected checkpoint advances the route.
        if (nextCheckpointIndex < checkpointOrder.Length &&
            other == GetExpectedCheckpoint(nextCheckpointIndex))
        {
            nextCheckpointIndex++;

            if (nextCheckpointIndex == checkpointOrder.Length)
            {
                // Sub-step linear interpolation inside the 0.02s physics tick for true 0.01s lap timing
                simTime = ComputeSubstepCrossingTime(other);
                SetStatus(STATUS_LAP_COMPLETE);
                UnityEngine.Debug.Log($"[CarAgent] Lap complete in {simTime:F2}s.");
            }
            else
            {
                SetStatus(STATUS_CHECKPOINT);
                Collider nextCp = GetExpectedCheckpoint(nextCheckpointIndex);
                UnityEngine.Debug.Log(
                    "[CarAgent] Correct checkpoint. Next: " +
                    (nextCp != null ? nextCp.gameObject.name : "null")
                );
            }
        }
    }

    private Collider GetExpectedCheckpoint(int stepIndex)
    {
        int n = checkpointOrder.Length;
        if (!reverseRoute)
            return checkpointOrder[stepIndex];

        if (keepLastAsFinish && n >= 2)
            return stepIndex == n - 1
                ? checkpointOrder[n - 1]
                : checkpointOrder[(n - 2) - stepIndex];

        return checkpointOrder[(n - 1) - stepIndex];
    }

    private double ComputeSubstepCrossingTime(Collider finishTrigger)
    {
        float moveDist = lastFixedMovement.magnitude;
        if (finishTrigger == null || moveDist <= 1e-5f)
            return simTime;

        Vector3 dir = lastFixedMovement / moveDist;
        float halfLen = carCollider != null
            ? Mathf.Abs(carCollider.size.z * transform.lossyScale.z) * 0.5f
            : 0.5f;

        Vector3 frontPrev = prevFixedPos + dir * halfLen;
        Vector3 entryPoint = finishTrigger.ClosestPoint(frontPrev);
        float distToTouch = Vector3.Dot(entryPoint - frontPrev, dir);
        float frac = Mathf.Clamp01(distToTouch / moveDist);
        return prevFixedTime + frac * Time.fixedDeltaTime;
    }

    // Priority when several events happen inside one step: crash/offtrack > lap > checkpoint > safe
    private static int Rank(int status)
    {
        switch (status)
        {
            case STATUS_CRASH:
            case STATUS_OFFTRACK:
                return 3;
            case STATUS_LAP_COMPLETE: return 2;
            case STATUS_CHECKPOINT: return 1;
            default: return 0;
        }
    }

    private void SetStatus(int newStatus)
    {
        if (Rank(newStatus) > Rank(pendingStatus))
            pendingStatus = newStatus;

        if (newStatus == STATUS_CRASH || newStatus == STATUS_OFFTRACK || newStatus == STATUS_LAP_COMPLETE)
            episodeOver = true;
    }

    private void InitStartRng()
    {
        startRng = randomSeed >= 0 ? new System.Random(randomSeed) : new System.Random();
        conditionRng = randomSeed >= 0 ? new System.Random(randomSeed + 1000) : new System.Random();
        conditionBagIndex = conditionBag.Length;
        episodeCounter = 0;
    }

    private int DrawNextCondition()
    {
        if (conditionRng == null)
            conditionRng = randomSeed >= 0 ? new System.Random(randomSeed + 1000) : new System.Random();

        if (conditionBagIndex >= conditionBag.Length)
        {
            // Fisher-Yates shuffle: guarantees balanced 25% coverage across S1F/S1R/S2F/S2R every 4 episodes.
            for (int i = conditionBag.Length - 1; i > 0; i--)
            {
                int j = conditionRng.Next(0, i + 1);
                int tmp = conditionBag[i];
                conditionBag[i] = conditionBag[j];
                conditionBag[j] = tmp;
            }
            conditionBagIndex = 0;
        }

        return conditionBag[conditionBagIndex++];
    }

    private float NextStartRange(float min, float max)
    {
        return (float)(min + startRng.NextDouble() * (max - min));
    }

    private void ResetCar()
    {
        if (reseedRngRequested)
        {
            InitStartRng();
            reseedRngRequested = false;
        }

        Vector3 basePosition = startPosition;
        Quaternion baseRotation = startRotation;

        if (randomizeConditionOnReset)
        {
            int cond = DrawNextCondition();
            bool hasObstacles = (cond == 2 || cond == 3); // S2F, S2R
            bool isReverse = (cond == 1 || cond == 3);    // S1R, S2R

            reverseRoute = isReverse;

            if (obstacleGroup != null)
            {
                obstacleGroup.SetActive(hasObstacles);
            }
            else if (episodeCounter == 0)
            {
                UnityEngine.Debug.LogWarning(
                    "[CarAgent] randomizeConditionOnReset is enabled, but obstacleGroup is not assigned in Inspector!"
                );
            }

            if (isReverse)
            {
                if (reverseStartPoint != null)
                {
                    basePosition = reverseStartPoint.position;
                    baseRotation = reverseStartPoint.rotation;
                }
                else
                {
                    baseRotation = startRotation * Quaternion.Euler(0f, 180f, 0f);
                }
            }

            episodeCounter++;
            string condLabel = (hasObstacles ? "S2" : "S1") + (isReverse ? "R" : "F");
            string firstName = (checkpointOrder != null && checkpointOrder.Length > 0)
                ? GetExpectedCheckpoint(0)?.gameObject.name
                : "none";
            string finishName = (checkpointOrder != null && checkpointOrder.Length > 0)
                ? GetExpectedCheckpoint(checkpointOrder.Length - 1)?.gameObject.name
                : "none";

            UnityEngine.Debug.Log(
                $"[CarAgent] Episode #{episodeCounter} | Condition={condLabel} | " +
                $"Obstacles={(hasObstacles ? "ON" : "OFF")} | Route={(isReverse ? "REVERSE" : "FORWARD")} " +
                $"(first={firstName}, finish={finishName})"
            );
        }

        Vector3 position = basePosition + new Vector3(0f, 0.05f, 0f);
        Quaternion rotation = baseRotation;

        if (randomizeStart && startRng != null)
        {
            float lat = NextStartRange(-startLateralRange, startLateralRange);
            float fwd = NextStartRange(-startForwardRange, startForwardRange);
            float yaw = NextStartRange(-startYawRange, startYawRange);

            Vector3 offset =
                (baseRotation * Vector3.right) * lat +
                (baseRotation * Vector3.forward) * fwd;

            position += offset;
            rotation = baseRotation * Quaternion.Euler(0f, yaw, 0f);
        }

        transform.SetPositionAndRotation(position, rotation);
        if (rb != null)
        {
            if (!rb.isKinematic)
            {
                rb.linearVelocity = Vector3.zero;
                rb.angularVelocity = Vector3.zero;
            }
            rb.position = position;
            rb.rotation = rotation;
        }

        pendingStatus = STATUS_SAFE;
        episodeOver = false;
        simTime = 0.0;
        prevFixedTime = 0.0;
        prevFixedPos = position;
        lastFixedMovement = Vector3.zero;
        nextCheckpointIndex = 0;
        fixedCount = 0;
        stepRequested = false;
        stepReady = false;
        targetSteering = 0f;
        targetThrottle = 0f;
    }

    private void CaptureCameraFrame()
    {
        if (agentCamera == null || renderTexture == null || texture2D == null)
            return;

        if (!renderTexture.IsCreated())
            renderTexture.Create();

        RenderTexture previous = RenderTexture.active;

        try
        {
            agentCamera.targetTexture = renderTexture;
            agentCamera.Render();
            RenderTexture.active = renderTexture;
            texture2D.ReadPixels(new Rect(0, 0, FrameWidth, FrameHeight), 0, 0);
            texture2D.Apply(false);

            byte[] jpg = texture2D.EncodeToJPG(JpegQuality);
            lock (frameLock)
            {
                latestFrameBytes = jpg;
            }
        }
        finally
        {
            RenderTexture.active = previous;
        }
    }

    // ------------------------------------------------------------------
    // Socket thread
    // ------------------------------------------------------------------
    private void RunServer()
    {
        try
        {
            // Loopback only: Python connects to 127.0.0.1. Use IPAddress.Any for remote training.
            server = new TcpListener(IPAddress.Loopback, port);
            server.Server.SetSocketOption(
                SocketOptionLevel.Socket, SocketOptionName.ReuseAddress, true);
            server.Start();

            while (isRunning)
            {
                TcpClient newClient = server.AcceptTcpClient();
                newClient.NoDelay = true;
                client = newClient;
                reseedRngRequested = true; // รีเซ็ตลำดับจุดเริ่มใหม่ทุกครั้งที่ Python ต่อเข้ามา (เทียบโมเดลชุด 30 รอบเท่ากันเป๊ะ)
                UnityEngine.Debug.Log("[CarAgent] Python connected.");

                try
                {
                    HandleClient(newClient);
                }
                catch (IOException) { }
                catch (SocketException) { }
                catch (ObjectDisposedException) { }
                finally
                {
                    newClient.Close();
                    client = null;
                    UnityEngine.Debug.Log("[CarAgent] Python disconnected. Waiting for a new connection.");
                }
            }
        }
        catch (SocketException) { }
        catch (ObjectDisposedException) { }
        catch (Exception ex)
        {
            UnityEngine.Debug.LogError("[CarAgent Socket Error] " + ex.Message);
        }
    }

    private void HandleClient(TcpClient tcp)
    {
        NetworkStream stream = tcp.GetStream();

        using (StreamReader reader = new StreamReader(
            stream, Encoding.UTF8, false, 1024, true))
        {
            string message;

            while (isRunning && (message = reader.ReadLine()) != null)
            {
                if (message == "RESET")
                {
                    resetComplete = false;
                    resetRequested = true;

                    while (isRunning && !resetComplete)
                        Thread.Sleep(1);
                }
                else
                {
                    string[] parts = message.Split(',');

                    if (parts.Length == 2 &&
                        float.TryParse(parts[0], NumberStyles.Float,
                            CultureInfo.InvariantCulture, out float steering) &&
                        float.TryParse(parts[1], NumberStyles.Float,
                            CultureInfo.InvariantCulture, out float throttle))
                    {
                        // อนุญาตช่วง [-maxSteeringMagnitude, +maxSteeringMagnitude] เพื่อรองรับ Dynamics DR
                        // (กรณีไม่เปิด DR ค่าจาก Python ยังอยู่ใน {-1, 0, +1} เหมือนเดิม)
                        targetSteering = Mathf.Clamp(steering, -maxSteeringMagnitude, maxSteeringMagnitude);
                        targetThrottle = Mathf.Clamp01(throttle);

                        // Let the main thread simulate N physics steps, then render a new frame.
                        stepReady = false;
                        stepRequested = true;

                        while (isRunning && !stepReady)
                            Thread.Sleep(1);
                    }
                    else
                    {
                        UnityEngine.Debug.LogWarning("[CarAgent] Bad command: " + message);
                    }
                }

                SendState(stream);
            }
        }
    }

    private void SendState(NetworkStream stream)
    {
        byte[] frame;
        lock (frameLock)
        {
            frame = latestFrameBytes ?? Array.Empty<byte>();
        }

        // [เพิ่ม] แปลงข้อมูล Raycast + เวลาจำลองเป็น byte array
        byte[] frameLength = BitConverter.GetBytes(frame.Length); // little-endian on x86/ARM
        byte[] leftBytes = BitConverter.GetBytes(currentDistLeft);
        byte[] rightBytes = BitConverter.GetBytes(currentDistRight);
        byte[] simTimeBytes = BitConverter.GetBytes(reportedSimTime);

        // เขียนข้อมูลลง Stream ตามลำดับ: Status(1B) -> DistLeft(4B) -> DistRight(4B) -> SimTime(4B) -> FrameLength(4B) -> Image
        stream.WriteByte((byte)reportedStatus);
        stream.Write(leftBytes, 0, leftBytes.Length);
        stream.Write(rightBytes, 0, rightBytes.Length);
        stream.Write(simTimeBytes, 0, simTimeBytes.Length);
        stream.Write(frameLength, 0, frameLength.Length);

        if (frame.Length > 0)
            stream.Write(frame, 0, frame.Length);

        stream.Flush();
    }

    private void Shutdown()
    {
        isRunning = false;
        try { client?.Close(); } catch { }
        try { server?.Stop(); } catch { }
    }

    void OnApplicationQuit()
    {
        Shutdown();
    }

    void OnDestroy()
    {
        Shutdown();

        if (renderTexture != null)
            renderTexture.Release();
    }
}
