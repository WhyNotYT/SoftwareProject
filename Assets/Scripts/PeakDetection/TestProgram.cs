using System;
using System.Threading;

class Program
{
    static void Main()
    {
        var dataSource = new TestDataSource();
        var analyzer = new PeakDetector();

        dataSource.Start();

        while (true)
        {
            SensorDataPoint point;

            if (dataSource.TryGetDataPoint(out point))
            {
                string classification = analyzer.ProcessDataPoint(point);

                if (classification != null)
                {
                    Console.WriteLine("Pin classification: " + classification);
                }
            }
            else
            {
                Thread.Sleep(1);
            }
        }
    }
}
