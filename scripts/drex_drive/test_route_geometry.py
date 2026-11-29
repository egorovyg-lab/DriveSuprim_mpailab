"""Synthetic geometry checks; no files, caches, or GPU."""

from math import atan2, cos, hypot, pi, sin
import unittest

from .route_geometry import Arc, GeometryError, Pose, Route


def axis(radius=None, sign=1, start=-12, end=82):
    if radius is None:
        return [[s,0.] for s in range(start,end+1,2)]
    return [[radius*sin(s/radius), sign*radius*(1-cos(s/radius))]
            for s in range(start,end+1,2)]


class Geometry(unittest.TestCase):
    def test_left_right_analytic_arc_and_se2(self):
        for radius in (22, 36, 80):
            for sign in (-1, 1):
                psi = 2.1
                transform = lambda x,y: [100+x*cos(psi)-y*sin(psi), -200+x*sin(psi)+y*cos(psi)]
                knots = [transform(x,y) for x,y in axis(radius,sign,end=70)]
                route = Route(knots,Pose(100,-200,psi))
                self.assertEqual(route.local(0),[0.,0.,0.])
                for s in (5,15,31):
                    x,y,yaw = route.local(s)
                    self.assertAlmostEqual(x,radius*sin(s/radius),delta=.002)
                    self.assertAlmostEqual(y,sign*radius*(1-cos(s/radius)),delta=.002)
                    self.assertAlmostEqual(yaw,sign*s/radius,delta=.002)
                    p = route.pose(s)
                    q = route.project(p.x,p.y)
                    self.assertAlmostEqual(q.s,s,delta=1e-6)
                    self.assertAlmostEqual(q.lateral,0,delta=1e-7)

    def test_offset_no_snap_and_physical_arc(self):
        origin = Pose(.19,.65,.071)
        route = Route(axis(32),origin)
        h = .001
        x,y,yaw = route.local(h)
        self.assertAlmostEqual(atan2(y,x),0,delta=.001)
        self.assertAlmostEqual(hypot(x,y),h,delta=1e-5)
        points = [route.pose(i/10) for i in range(401)]
        length = sum(hypot(b.x-a.x,b.y-a.y) for a,b in zip(points,points[1:]))
        self.assertAlmostEqual(length,40.,delta=.001)
        self.assertLess(points[-1].x,36)

    def test_endpoint_ambiguous_and_crossing(self):
        with self.assertRaisesRegex(GeometryError,"endpoint_projection"):
            Route(axis(start=0),Pose(0.,0.,0.))
        with self.assertRaisesRegex(GeometryError,"insufficient_route"):
            Route(axis(end=4),Pose(0.,0.,0.)).pose(5.)

        def parabola(u):
            x = u-10
            return Pose(x,x*x/8,atan2(x/4,1)), hypot(1,x/4)

        # Scale u to keep speed below the table's parameter-to-arc bound.
        arc = Arc(lambda u: (parabola(u/2)[0],parabola(u/2)[1]/2),[0,40],.05)
        with self.assertRaisesRegex(GeometryError,"ambiguous_projection"):
            arc.project(0.,5.)

        def eight(u):
            return Pose(sin(u),sin(2*u),atan2(2*cos(2*u),cos(u))),hypot(cos(u),2*cos(2*u))

        cross = Arc(lambda u: (eight(u/2)[0],eight(u/2)[1]/2),[-.4,2*pi+.4],.05)
        with self.assertRaisesRegex(GeometryError,"self_intersection|near_self_contact"):
            cross.check_crossings()

    def test_nonlocal_sampled_near_contact(self):
        # The first and last chords don't cross, but pass within 4 cm.
        arc = object.__new__(Arc)
        arc.poses = [Pose(x, y, 0.) for x, y in ((0., 0.), (2., 0.), (3., 1.), (1., 1.), (0., .04))]
        arc.ss = [0., 2., 4., 6., 8.]
        with self.assertRaisesRegex(GeometryError, "near_self_contact"):
            arc.check_crossings()


if __name__ == "__main__":
    unittest.main()
