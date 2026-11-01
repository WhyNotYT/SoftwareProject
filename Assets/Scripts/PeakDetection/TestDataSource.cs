using System;
using System.Collections.Concurrent;
using System.Globalization;
using System.IO;
using System.Net;
using System.Net.Sockets;
using System.Text;
using System.Threading;

public struct SensorDataPoint
{
    public long TimestampNs { get; }
    public double X { get; }
    public double Y { get; }
    public double Z { get; }

    public SensorDataPoint(long timestampNs, double x, double y, double z)
    {
        TimestampNs = timestampNs;
        X = x;
        Y = y;
        Z = z;
    }
}

public class TestDataSource
{
    private const int PORT = 5000;
    private const string SENSOR_TYPE = "accel";

    private readonly ConcurrentQueue<SensorDataPoint> queue =
        new ConcurrentQueue<SensorDataPoint>();

    private TcpListener listener;
    private TcpClient activeClient;
    private Thread receiveThread;
    private volatile bool running;

    // Start the network receiver
    public void Start()
    {
        listener = new TcpListener(IPAddress.Any, PORT);
        listener.Start();

        running = true;

        receiveThread = new Thread(ReceiveData);
        receiveThread.IsBackground = true;
        receiveThread.Start();

        Console.WriteLine($"Listening on port {PORT}...");
    }

    // Network receiving loop
    private void ReceiveData()
    {
        while (running)
        {
            TcpClient client = null;

            try
            {
                client = listener.AcceptTcpClient();
                activeClient = client;

                if (!running)
                    break;

                Console.WriteLine("Connected!");

                using (var reader = new StreamReader(
                    client.GetStream(), Encoding.UTF8))
                {
                    string line;

                    while (running && (line = reader.ReadLine()) != null)
                    {
                        if (TryParseData(line, out SensorDataPoint point))
                        {
                            queue.Enqueue(point);
                        }
                    }
                }

                Console.WriteLine("Disconnected");
            }
            catch (Exception ex)
            {
                if (running)
                    Console.WriteLine($"Network error: {ex.Message}");
            }
            finally
            {
                if (client != null)
                    client.Close();

                if (ReferenceEquals(activeClient, client))
                    activeClient = null;
            }
        }
    }

    // Parse one CSV row
    private bool TryParseData(string line, out SensorDataPoint point)
    {
        point = default(SensorDataPoint);

        string[] fields = line.Split(',');

        if (fields.Length != 5 || fields[0].Trim() == "t_ns")
            return false;

        if (fields[1].Trim() != SENSOR_TYPE)
            return false;

        if (!long.TryParse(fields[0], NumberStyles.Integer,
                CultureInfo.InvariantCulture, out long t_ns))
            return false;

        if (!double.TryParse(fields[2], NumberStyles.Float,
                CultureInfo.InvariantCulture, out double x))
            return false;

        if (!double.TryParse(fields[3], NumberStyles.Float,
                CultureInfo.InvariantCulture, out double y))
            return false;

        if (!double.TryParse(fields[4], NumberStyles.Float,
                CultureInfo.InvariantCulture, out double z))
            return false;

        point = new SensorDataPoint(t_ns, x, y, z);
        return true;
    }

    // Retrieve one sample from the queue
    public bool TryGetDataPoint(out SensorDataPoint point)
    {
        return queue.TryDequeue(out point);
    }

    // Stop the receiver
    public void Stop()
    {
        running = false;

        if (listener != null)
            listener.Stop();

        if (activeClient != null)
            activeClient.Close();

        if (receiveThread != null && receiveThread.IsAlive)
            receiveThread.Join();
    }
}
